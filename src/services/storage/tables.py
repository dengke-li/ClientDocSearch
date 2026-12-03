"""
Database tables, as SQLAlchemy ORM models.

These are persistence models only: `PostgresStorageService` maps them to and
from the domain models in `src/models`. Any change here needs an Alembic
migration (`just migration "describe the change"`); a test checks they agree.
"""

from datetime import datetime
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    Computed,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Text,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ClientRow(Base):
    __tablename__ = "clients"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    first_name: Mapped[str] = mapped_column(Text)
    last_name: Mapped[str] = mapped_column(Text)
    email: Mapped[str] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    social_links: Mapped[list[str]] = mapped_column(
        ARRAY(Text), server_default=text("'{}'")
    )
    # Search columns, computed by the application (it owns tokenization:
    # camelCase splitting, accent folding).
    # `search_text`: lower-cased words of name, email and description.
    # `search_compact`: each field with separators removed, joined by "|".
    search_text: Mapped[str] = mapped_column(Text)
    search_compact: Mapped[str] = mapped_column(Text)

    __table_args__ = (
        Index("clients_email_key", func.lower(email), unique=True),
        Index(
            "clients_search_text_trgm",
            search_text,
            postgresql_using="gin",
            postgresql_ops={"search_text": "gin_trgm_ops"},
        ),
        Index(
            "clients_search_compact_trgm",
            search_compact,
            postgresql_using="gin",
            postgresql_ops={"search_compact": "gin_trgm_ops"},
        ),
    )


# Full-text (keyword) side of hybrid search; titles weigh more.
DOCUMENT_SEARCH_VECTOR = (
    "setweight(to_tsvector('english'::regconfig, title), 'A'::\"char\") || "
    "setweight(to_tsvector('english'::regconfig, content), 'B'::\"char\")"
)


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[UUID] = mapped_column(primary_key=True)
    client_id: Mapped[UUID] = mapped_column(
        ForeignKey("clients.id", ondelete="CASCADE")
    )
    title: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    search_vector: Mapped[str] = mapped_column(
        TSVECTOR, Computed(DOCUMENT_SEARCH_VECTOR, persisted=True), deferred=True
    )

    __table_args__ = (
        Index("documents_client_id", client_id, created_at),
        Index("documents_search_vector", search_vector, postgresql_using="gin"),
    )


class ChunkRow(Base):
    """
    Semantic side of hybrid search: documents are split into chunks that fit
    the embedding model's context, each with its own vector.
    """

    __tablename__ = "document_chunks"

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    # Denormalised so client-scoped vector search needs no join.
    client_id: Mapped[UUID] = mapped_column()
    chunk_index: Mapped[int] = mapped_column(Integer, primary_key=True)
    text: Mapped[str] = mapped_column(Text)
    # The column's dimension depends on the configured embedding model, so it
    # is set by the migration (vector(N)), not here.
    embedding: Mapped[list[float]] = mapped_column(Vector())

    __table_args__ = (
        Index(
            "document_chunks_embedding",
            embedding,
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        Index("document_chunks_client_id", client_id),
    )


class SummaryRow(Base):
    """LLM summaries, generated on first request and kept (documents are
    immutable). Keyed by model, so changing models regenerates them."""

    __tablename__ = "document_summaries"

    document_id: Mapped[UUID] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    model: Mapped[str] = mapped_column(Text, primary_key=True)
    summary: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
