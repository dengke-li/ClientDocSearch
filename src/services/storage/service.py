import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import psycopg
from pgvector.sqlalchemy import Vector as VectorType
from sqlalchemy import ARRAY, Text, bindparam, create_engine, func, insert, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from src.models.client import Client
from src.models.document import Document, DocumentSummary
from src.models.errors import ConflictError
from src.services.ai.embedding import Vector
from src.services.search.text import normalize, tokenize
from src.services.storage import schema
from src.services.storage.tables import ChunkRow, ClientRow, DocumentRow, SummaryRow

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoredChunk:
    index: int
    text: str
    embedding: Vector


@dataclass(frozen=True)
class DocumentHit:
    document: Document
    # Cosine similarity of the best-matching chunk, in [-1, 1].
    semantic: float
    # Postgres full-text rank (ts_rank_cd) of the user's own words, >= 0.
    keyword: float
    # Full-text rank of the synonym phrases the query was expanded with, >= 0.
    synonym: float
    # Text of the best-matching chunk.
    passage: str


class StorageService(ABC):
    """
    Persistence boundary for clients, documents and document vectors.

    Services depend on this interface only; the Postgres implementation can be
    swapped (e.g. for a dedicated vector database) without touching them.
    """

    @abstractmethod
    def add_client(self, client: Client) -> Client: ...

    @abstractmethod
    def get_client(self, id: str) -> Client | None: ...

    @abstractmethod
    def get_client_by_email(self, email: str) -> Client | None: ...

    @abstractmethod
    def list_clients(self) -> list[Client]: ...

    @abstractmethod
    def find_client_candidates(self, query: str, limit: int) -> list[Client]:
        """Clients plausibly matching `query`, for the search service to rank."""

    @abstractmethod
    def add_document(
        self, document: Document, chunks: list[StoredChunk]
    ) -> Document: ...

    @abstractmethod
    def get_document(self, id: str) -> Document | None: ...

    @abstractmethod
    def list_documents(self, client_id: str | None = None) -> list[Document]: ...

    @abstractmethod
    def search_documents(
        self,
        embedding: Vector,
        query: str,
        limit: int,
        client_id: str | None = None,
        expansions: Sequence[str] = (),
    ) -> list[DocumentHit]:
        """
        Hybrid retrieval: the union of the documents with the nearest chunks to
        `embedding` and the documents matching `query`'s words or one of the
        `expansions` phrases, each with all three scores.
        """

    @abstractmethod
    def get_summary(self, document_id: str, model: str) -> DocumentSummary | None: ...

    @abstractmethod
    def add_summary(self, summary: DocumentSummary) -> DocumentSummary:
        """Stores `summary` unless one exists for its document and model; returns
        the stored one (the first writer wins)."""


def _uuid(value: str) -> UUID | None:
    try:
        return UUID(value)
    except (ValueError, TypeError, AttributeError):
        return None


def _client_search_columns(client: Client) -> tuple[str, str]:
    fields = [client.full_name, str(client.email), client.description or ""]
    text = " ".join(t for f in fields for t in tokenize(f, drop_stopwords=False))
    compact = "|".join(normalize(f) for f in fields)
    return text, compact


# The mappers accept ORM rows and plain result rows alike (attribute access).
def _client(row: Any) -> Client:
    return Client(
        id=str(row.id),
        first_name=row.first_name,
        last_name=row.last_name,
        email=row.email,
        description=row.description,
        social_links=list(row.social_links),
    )


def _document(row: Any) -> Document:
    return Document(
        id=str(row.id),
        client_id=str(row.client_id),
        title=row.title,
        content=row.content,
        created_at=row.created_at,
    )


def _summary(row: SummaryRow) -> DocumentSummary:
    return DocumentSummary(
        document_id=str(row.document_id),
        summary=row.summary,
        model=row.model,
        created_at=row.created_at,
    )


def _escape_like(value: str) -> str:
    """
    Escapes LIKE's wildcards so user input matches literally: "%" (any text)
    and "_" (any one character) get a backslash, Postgres's default LIKE escape
    character. The backslash itself is escaped first, so the escapes added
    afterwards aren't doubled.
    """
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# Minimum pg_trgm word similarity for a client to be a search candidate. Low on
# purpose: this only pre-filters; the search service does the precise ranking.
TRIGRAM_THRESHOLD = 0.3
# Nearest chunks fetched per requested document, as several chunks of one
# document may be among the nearest.
CHUNKS_PER_DOCUMENT = 4

# Search queries use Postgres-specific operators (pg_trgm `<%`, pgvector `<=>`,
# full-text `@@`), CTEs and a LATERAL join, so they stay as SQL rather than
# SQLAlchemy expressions. Parameters are bound, never interpolated.
CLIENT_CANDIDATES_SQL = text(
    """
    -- Broad, index-backed pre-selection of clients; SearchService ranks them.
    -- A client is a candidate if either test passes.
    SELECT * FROM clients
    -- 1. Fuzzy word match. `a <% b` is true when some part of b looks like a
    --    (pg_trgm word similarity above the threshold set by the caller), on
    --    the space-separated words of name, email and description. Catches
    --    typos ("garcai"), prefixes ("jo") and partial words.
    WHERE :text <% search_text
    -- 2. Separator-free substring. Both sides have spaces, dots and "@"
    --    removed, so "NevisWealth" / "nevis wealth" find "neviswealth.com".
    --    The pattern is escaped (_escape_like) so "%" or "_" typed by the user
    --    are literal. Only for 3+ characters, as shorter strings would match
    --    nearly every client.
       OR (length(:compact) >= 3 AND search_compact LIKE '%' || :like || '%')
    -- Most similar first, so the LIMIT keeps the best candidates; id breaks
    -- ties deterministically.
    ORDER BY word_similarity(:text, search_text) DESC, id
    LIMIT :limit
    """
)

# Hybrid document retrieval in one round trip. Each WITH step is a named
# subquery: `nearest` (meaning) and `keyword` (words and synonym phrases) each
# propose documents, `candidates` merges them, and the final SELECT computes
# all three raw signals for every candidate, whichever step proposed it.
SEARCH_DOCUMENTS_SQL = text(
    """
    -- Step 1. Semantic candidates. The chunks closest in meaning to the query
    -- (`<=>` is pgvector's cosine distance - 0 for identical directions, so
    -- ascending order is "most similar first"). Several chunks of the same
    -- document can be among the nearest, so the caller asks for more chunks
    -- than documents (limit x CHUNKS_PER_DOCUMENT).
    WITH nearest AS (
    -- Uses HNSW index (vector_cosine_ops) to find matches quickly
        SELECT document_id FROM document_chunks
        -- No client filter when client_id is NULL; the CAST gives the NULL
        -- parameter a type so Postgres can compare it.
        WHERE CAST(:client_id AS uuid) IS NULL OR client_id = :client_id
        ORDER BY embedding <=> CAST(:embedding AS vector)
        LIMIT :chunks
    ),
    -- Step 2. The full-text queries, built once and reused below.
    q AS (
        SELECT
            -- The user's words, OR-ed: any of them may match.
            -- plainto_tsquery stems and drops stopwords, giving
            -- 'address' & 'proof' (all words required); replacing " & " with
            -- " | " makes it 'address' | 'proof' (any word). nullif turns an
            -- empty query (only stopwords, e.g. "the") into NULL, which matches
            -- nothing instead of raising an error.
            CAST(nullif(replace(
                CAST(plainto_tsquery('english', :query) AS text), ' & ', ' | '
            ), '') AS tsquery) AS words,
            -- Synonym phrases, each matched as an exact phrase.
            -- phraseto_tsquery makes 'utility' <-> 'bill' (adjacent, in this
            -- order); the phrases are then OR-ed:
            -- ('utility' <-> 'bill') | ('bank' <-> 'statement') | ...
            -- Phrases that are only stopwords produce '' and are skipped. No
            -- expansions at all gives NULL, which matches nothing.
            (
                SELECT CAST(string_agg('(' || CAST(t AS text) || ')', ' | ')
                            AS tsquery)
                FROM unnest(CAST(:expansions AS text[])) AS phrase,
                     phraseto_tsquery('english', phrase) AS t
                WHERE CAST(t AS text) <> ''
            ) AS synonyms
    ),
    -- Step 3. Keyword candidates, with both full-text ranks.
    keyword AS (
        -- fulltext search based on column `search_vector` in the documents table
        -- (title weighted above content; `@@` is "matches" and uses the GIN
        -- index). ts_rank_cd is NULL when its query is NULL, hence coalesce.
        SELECT d.id AS document_id,
               coalesce(ts_rank_cd(d.search_vector, q.words), 0) AS keyword,
               coalesce(ts_rank_cd(d.search_vector, q.synonyms), 0) AS synonym
        FROM documents d, q
        WHERE (d.search_vector @@ q.words OR d.search_vector @@ q.synonyms)
          AND (CAST(:client_id AS uuid) IS NULL OR d.client_id = :client_id)
        -- Keep the documents with the strongest of the two ranks.
        ORDER BY greatest(
            ts_rank_cd(d.search_vector, q.words),
            ts_rank_cd(d.search_vector, q.synonyms)
        ) DESC NULLS LAST
        LIMIT :limit
    ),
    -- Step 4. Every document proposed by either step, once (UNION removes
    -- duplicates).
    candidates AS (
        SELECT document_id FROM nearest
        UNION
        SELECT document_id FROM keyword
    )
    -- Step 5. All signals for each candidate. A document found only by meaning
    -- has no `keyword` row, so its ranks default to 0 (LEFT JOIN + coalesce);
    -- one found only by keyword still gets its semantic similarity below.
    SELECT d.id, d.client_id, d.title, d.content, d.created_at,
           -- Cosine distance back to similarity (1 = same direction).
           1 - best.distance AS semantic,
           coalesce(keyword.keyword, 0) AS keyword,
           coalesce(keyword.synonym, 0) AS synonym,
           best.text AS passage
    FROM candidates
    JOIN documents d ON d.id = candidates.document_id
    LEFT JOIN keyword ON keyword.document_id = d.id
    -- LATERAL runs this subquery once per candidate document `d`: its single
    -- closest chunk gives both the semantic score and the passage shown to
    -- the user. Exact (it reads only that document's chunks), so it also
    -- corrects any ordering slack from the approximate index in step 1.
    CROSS JOIN LATERAL (
        -- calculate similarity between the query embedding and document chunks for every doc
        SELECT text, embedding <=> CAST(:embedding AS vector) AS distance
        FROM document_chunks
        WHERE document_id = d.id
        ORDER BY distance
        LIMIT 1
    ) best
    """
).bindparams(
    bindparam("embedding", type_=VectorType()),
    bindparam("expansions", type_=ARRAY(Text)),
)


class PostgresStorageService(StorageService):
    """
    Postgres + pgvector storage via SQLAlchemy: the ORM for plain reads and
    writes, SQL text for the search queries. The schema is managed by Alembic.
    """

    def __init__(self, database_url: str, dimension: int, pool_size: int = 10):
        self.dimension = dimension
        self.engine = create_engine(
            schema.engine_url(database_url), pool_size=pool_size, pool_pre_ping=True
        )
        # Objects stay readable after commit; they're mapped to domain models
        # before the session closes anyway.
        self.session = sessionmaker(self.engine, expire_on_commit=False)
        self._initialized = False

    def initialize(self) -> None:
        """Migrates the schema to the latest revision. Idempotent."""
        if self._initialized:
            return
        schema.upgrade(self.engine, embedding_dimension=self.dimension)
        self._check_dimension()
        self._initialized = True

    def _check_dimension(self) -> None:
        with self.engine.connect() as conn:
            stored = conn.scalar(
                text(
                    "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                    "WHERE attrelid = 'document_chunks'::regclass "
                    "AND attname = 'embedding'"
                )
            )
        if stored != f"vector({self.dimension})":
            raise RuntimeError(
                f"document_chunks.embedding is {stored} but the embedding model "
                f"produces vector({self.dimension}). Re-index after changing models."
            )

    def close(self) -> None:
        self.engine.dispose()
        self._initialized = False

    def truncate(self) -> None:
        """Deletes all data. For tests."""
        with self.engine.begin() as conn:
            conn.execute(
                text("TRUNCATE clients, documents, document_chunks, document_summaries")
            )

    # --- Clients ----------------------------------------------------------

    def add_client(self, client: Client) -> Client:
        search_text, search_compact = _client_search_columns(client)
        row = ClientRow(
            id=UUID(client.id),
            first_name=client.first_name,
            last_name=client.last_name,
            email=str(client.email),
            description=client.description,
            social_links=client.social_links,
            search_text=search_text,
            search_compact=search_compact,
        )
        try:
            with self.session.begin() as session:
                session.add(row)
        except IntegrityError as exc:
            if isinstance(exc.orig, psycopg.errors.UniqueViolation):
                raise ConflictError(
                    f"A client with email {client.email} already exists."
                ) from exc
            raise
        return client

    def get_client(self, id: str) -> Client | None:
        if (uuid := _uuid(id)) is None:
            return None
        with self.session() as session:
            row = session.get(ClientRow, uuid)
            return _client(row) if row else None

    def get_client_by_email(self, email: str) -> Client | None:
        # Matches the functional unique index on lower(email).
        query = select(ClientRow).where(
            func.lower(ClientRow.email) == func.lower(email.strip())
        )
        with self.session() as session:
            row = session.scalar(query)
            return _client(row) if row else None

    def list_clients(self) -> list[Client]:
        query = select(ClientRow).order_by(ClientRow.last_name, ClientRow.id)
        with self.session() as session:
            return [_client(r) for r in session.scalars(query)]

    def find_client_candidates(self, query: str, limit: int) -> list[Client]:
        search_text = " ".join(tokenize(query, drop_stopwords=False))
        compact = normalize(query)
        if not search_text and not compact:
            return []
        with self.session.begin() as session:
            # Transaction-local, so pooled connections keep the default.
            session.execute(
                text(
                    "SELECT set_config('pg_trgm.word_similarity_threshold', :t, true)"
                ),
                {"t": str(TRIGRAM_THRESHOLD)},
            )
            rows = session.scalars(
                select(ClientRow).from_statement(CLIENT_CANDIDATES_SQL),
                {
                    "text": search_text,
                    "compact": compact,
                    "like": _escape_like(compact),
                    "limit": limit,
                },
            )
            return [_client(r) for r in rows]

    # --- Documents --------------------------------------------------------

    def add_document(self, document: Document, chunks: list[StoredChunk]) -> Document:
        # One transaction: a document is never stored without its vectors.
        with self.session.begin() as session:
            session.add(
                DocumentRow(
                    id=UUID(document.id),
                    client_id=UUID(document.client_id),
                    title=document.title,
                    content=document.content,
                    created_at=document.created_at,
                )
            )
            session.flush()
            if chunks:
                # Bulk INSERT (executemany), not one ORM object per chunk.
                session.execute(
                    insert(ChunkRow),
                    [
                        {
                            "document_id": UUID(document.id),
                            "client_id": UUID(document.client_id),
                            "chunk_index": c.index,
                            "text": c.text,
                            "embedding": c.embedding,
                        }
                        for c in chunks
                    ],
                )
        return document

    def get_document(self, id: str) -> Document | None:
        if (uuid := _uuid(id)) is None:
            return None
        with self.session() as session:
            row = session.get(DocumentRow, uuid)
            return _document(row) if row else None

    def list_documents(self, client_id: str | None = None) -> list[Document]:
        query = select(DocumentRow).order_by(DocumentRow.created_at, DocumentRow.id)
        if client_id is not None:
            if (uuid := _uuid(client_id)) is None:
                return []
            query = query.where(DocumentRow.client_id == uuid)
        with self.session() as session:
            return [_document(r) for r in session.scalars(query)]

    def search_documents(
        self,
        embedding: Vector,
        query: str,
        limit: int,
        client_id: str | None = None,
        expansions: Sequence[str] = (),
    ) -> list[DocumentHit]:
        client_uuid = None
        if client_id is not None and (client_uuid := _uuid(client_id)) is None:
            return []
        with self.session.begin() as session:
            # Keep scanning the HNSW index until enough rows pass the client
            # filter (pgvector version >= 0.8), instead of returning too few.
            session.execute(text("SET LOCAL hnsw.iterative_scan = relaxed_order"))
            rows = session.execute(
                SEARCH_DOCUMENTS_SQL,
                {
                    "embedding": embedding,
                    "query": query,
                    "expansions": list(expansions),
                    "client_id": client_uuid,
                    "limit": limit,
                    "chunks": limit * CHUNKS_PER_DOCUMENT,
                },
            ).all()
        return [
            DocumentHit(
                document=_document(r),
                semantic=float(r.semantic),
                keyword=float(r.keyword),
                synonym=float(r.synonym),
                passage=r.passage,
            )
            for r in rows
        ]

    # --- Summaries --------------------------------------------------------

    def get_summary(self, document_id: str, model: str) -> DocumentSummary | None:
        if (uuid := _uuid(document_id)) is None:
            return None
        with self.session() as session:
            row = session.get(SummaryRow, (uuid, model))
            return _summary(row) if row else None

    def add_summary(self, summary: DocumentSummary) -> DocumentSummary:
        insert_row = (
            pg_insert(SummaryRow)
            .values(
                document_id=UUID(summary.document_id),
                model=summary.model,
                summary=summary.summary,
                created_at=summary.created_at,
            )
            .on_conflict_do_nothing()
        )
        with self.session.begin() as session:
            session.execute(insert_row)
            row = session.get(SummaryRow, (UUID(summary.document_id), summary.model))
            return _summary(row)
