"""
Search across clients and documents.

Clients are matched lexically on their name, email and description: exact
token > prefix > substring > fuzzy (typo-tolerant). Social links are not
searched - URLs are mostly boilerplate ("https", "www", "linkedin") that would
match unrelated clients. Queries are also compared with all separators removed,
so "NevisWealth", "nevis wealth" and "neviswealth" all match the email domain
"neviswealth.com". Postgres trigram indexes pre-select candidates; they are
ranked here.

Documents are found by hybrid search, combining three signals:

- semantic: cosine similarity between the query embedding and the document's
  best-matching chunk (pgvector);
- keyword: Postgres full-text rank of the query's own words;
- customized synonyms: full-text rank of related phrases from the domain thesaurus, e.g.
  "address proof" -> "utility bill". Embedding models do not know such
  domain equivalences (measured: a utility bill is no closer to "address
  proof" than a passport), so they are encoded explicitly.

Each signal is mapped to [0, 1] and combined with a noisy-OR, so one strong
signal is enough to match and consistent signals reinforce each other. Client
and document scores are both in [0, 1] so mixed results rank together.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from src.models.client import Client
from src.models.search import (
    ClientMatch,
    DocumentMatch,
    ScoreDetails,
    SearchMatch,
    SearchType,
)
from src.services.ai.embedding import Embedder
from src.services.search.synonyms import Thesaurus
from src.services.search.text import normalize, stem, terms, tokenize
from src.services.storage.service import DocumentHit, StorageService

# --- Client matching -------------------------------------------------------

CLIENT_FIELD_WEIGHTS: dict[str, float] = {"name": 1.0, "email": 1.0, "description": 0.7}
EXACT, PREFIX, SUBSTRING, FUZZY = 1.0, 0.9, 0.8, 0.7
FUZZY_THRESHOLD = 0.8
MIN_CLIENT_SCORE = 0.25
# Trigram pre-selection is broad; this many candidates are re-ranked.
CLIENT_CANDIDATES = 200

# --- Document ranking ------------------------------------------------------

# Cosine similarities are mapped linearly from [floor, ceiling] to [0, 1].
# Calibrated for BAAI/bge-small-en-v1.5 with its query instruction: unrelated
# query/document pairs score up to ~0.55, clearly relevant ones 0.65-0.80.
SIMILARITY_FLOOR = 0.55
SIMILARITY_CEILING = 0.80
# Full-text ranks are unbounded; `rank / (rank + K)` maps them to [0, 1). A
# single match in the content (rank 0.4) maps to ~0.67, in the title to ~0.83.
KEYWORD_HALF_RANK = 0.2
# Synonyms count for less than the user's own words, so literal matches rank
# first.
SYNONYM_WEIGHT = 0.7
MIN_DOCUMENT_SCORE = 0.15
# Candidates fetched per requested result, before scoring and filtering.
DOCUMENT_CANDIDATE_FACTOR = 3


@dataclass(frozen=True)
class _Field:
    name: str
    tokens: frozenset[str]
    # Every value with separators removed; use "|" to join them.
    joined: str

    @classmethod
    def build(cls, name: str, values: Iterable[str]) -> "_Field":
        values = [v for v in values if v]
        tokens = {t for v in values for t in tokenize(v, drop_stopwords=False)}
        tokens |= {stem(t) for t in tokens}
        return cls(
            name=name,
            tokens=frozenset(tokens),
            joined="|".join(normalize(v) for v in values),
        )

    def match(self, term: str) -> float:
        """
        How well one query term matches this field, in [0, 1]. The strongest
        kind of match wins; examples against the email field of
        john.doe@neviswealth.com (tokens {john, doe, neviswealth, com},
        joined "johndoeneviswealthcom"):

        - EXACT (1.0): a whole token, or the whole field  - "neviswealth"
        - PREFIX (0.9): the start of a token              - "nevis"
        - SUBSTRING (0.8): anywhere in the joined field   - "wealth"
        - FUZZY (0.7 x similarity): a token, misspelled   - "jon" ~ "john"
        """
        if not term or not self.tokens:
            return 0.0
        # `term == self.joined` covers a query equal to the whole value with
        # its separators removed, e.g. "johndoeneviswealthcom".
        if term in self.tokens or term == self.joined:
            return EXACT
        # Two characters minimum: a single letter is the prefix of too much.
        if len(term) >= 2 and any(t.startswith(term) for t in self.tokens):
            return PREFIX
        # `joined` has the separators removed, so substrings can span tokens
        # ("doenevis"), but not values: "|" separates the values of a field.
        if len(term) >= 3 and term in self.joined:
            return SUBSTRING
        if len(term) >= 3:
            # Typo tolerance: the best similarity (difflib's ratio, 2 x matching
            # characters / total characters) to any token of a similar length.
            # The length filter skips pointless comparisons ("jon" vs
            # "neviswealth") and stops short terms matching parts of long words.
            ratio = max(
                (
                    SequenceMatcher(None, term, t).ratio()
                    for t in self.tokens
                    if abs(len(t) - len(term)) <= 2
                ),
                default=0.0,
            )
            # 0.8 accepts one missing letter or a swapped pair in most names
            # ("jon" ~ "john" 0.86, "garcai" ~ "garcia" 0.83) and rejects
            # different words of similar shape. Very short words are stricter:
            # "jhon" ~ "john" is only 0.75, so it does not match.
            if ratio >= FUZZY_THRESHOLD:
                # Scaled by the similarity, so closer spellings rank higher;
                # always below SUBSTRING (0.7 x ratio <= 0.7).
                return FUZZY * ratio
        return 0.0


def _client_fields(client: Client) -> list[_Field]:
    return [
        _Field.build("name", [client.full_name]),
        _Field.build("email", [str(client.email)]),
        _Field.build("description", [client.description or ""]),
    ]


def _score_terms(
    query_terms: Sequence[str], fields: Sequence[_Field]
) -> tuple[float, set[str]]:
    """
    Scores a client: each query term takes its best weighted match across the
    fields, and the client's score is the mean over the terms. Returns the
    score and the names of every field that matched some term.

    The mean means every term counts: "maria surgeon" scores (1.0 for the name
    + 0.7 for the description) / 2 = 0.85 against Maria Garcia, while
    "maria rothschild" scores (1.0 + 0) / 2 = 0.5. A client matching all the
    terms ranks above one matching only some.
    """
    total, matched = 0.0, set()
    for term in query_terms:
        best = 0.0
        for field in fields:
            # The field weight makes a description match (0.7) count less than
            # the same match in the name or email (1.0).
            score = CLIENT_FIELD_WEIGHTS[field.name] * field.match(term)
            if score > 0:
                # Every matching field is reported, not only the best one.
                matched.add(field.name)
            best = max(best, score)
        total += best
    return total / len(query_terms), matched


# --- Document scoring ------------------------------------------------------


def _semantic(similarity: float) -> float:
    """
    Maps a cosine similarity to [0, 1]. With bge-small even unrelated texts
    score ~0.5, so raw similarity is not a usable score: everything at or
    below the floor (0.55, "unrelated") becomes 0, everything at or above the
    ceiling (0.80, "clearly the same topic") becomes 1, linear in between.
    E.g. 0.675 -> 0.5.
    """
    scaled = (similarity - SIMILARITY_FLOOR) / (SIMILARITY_CEILING - SIMILARITY_FLOOR)
    return min(1.0, max(0.0, scaled))


def _saturate(rank: float) -> float:
    """
    Maps an unbounded full-text rank to [0, 1): rank / (rank + 0.2). Equals 0.5
    at rank 0.2 and approaches 1 as the rank grows, so more occurrences help,
    with diminishing returns. E.g. 0.1 -> 0.33, 0.4 -> 0.67, 1.0 -> 0.83.
    """
    return rank / (rank + KEYWORD_HALF_RANK) if rank > 0 else 0.0


def score_document(hit: DocumentHit) -> ScoreDetails:
    """
    Combines the three signals into one score with a "noisy-OR":

        total = 1 - (1 - semantic) x (1 - keyword) x (1 - 0.7 x synonyms)

    Read it as "the probability that at least one signal is right": each
    `(1 - signal)` is the chance that signal is wrong, and the document is
    irrelevant only if all of them are. So:

    - one strong signal is enough: keyword 0.8 alone -> 0.8;
    - agreeing signals reinforce: semantic 0.5 and keyword 0.5 -> 0.75;
    - a zero signal changes nothing (x 1), unlike an average, which a
      missing signal would drag down;
    - the result stays in [0, 1], like client scores, so both rank together.

    Synonyms are weighted down (x 0.7), so a document containing the user's
    own words outranks one that only contains a related phrase.
    """
    semantic = _semantic(hit.semantic)
    keyword = _saturate(hit.keyword)
    synonyms = _saturate(hit.synonym)
    total = 1 - (1 - semantic) * (1 - keyword) * (1 - SYNONYM_WEIGHT * synonyms)
    return ScoreDetails(
        total=round(total, 4),
        semantic=round(semantic, 4),
        keyword=round(keyword, 4),
        synonyms=round(synonyms, 4),
    )


def _contains(sequence: Sequence[str], phrase: Sequence[str]) -> bool:
    """
    Whether `phrase` appears in `sequence` as consecutive items, e.g.
    ["utility", "bill"] in ["the", "utility", "bill", "for"]. Slides a window
    of len(phrase) over `sequence`, the same "exact phrase" rule as the SQL
    (phraseto_tsquery), so reported matches agree with the synonym score.
    """
    n = len(phrase)
    return n > 0 and any(
        tuple(sequence[i : i + n]) == tuple(phrase)
        for i in range(len(sequence) - n + 1)
    )


def _dedupe(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))


def _ranked[M: SearchMatch](matches: Iterable[M]) -> list[M]:
    """Highest score first; ties broken deterministically (clients first, id)."""

    def key(match: SearchMatch) -> tuple:
        item = match.client if isinstance(match, ClientMatch) else match.document
        return (-match.score, isinstance(match, DocumentMatch), item.id)

    return sorted(matches, key=key)


class SearchService:
    def __init__(
        self,
        storage: StorageService,
        embedder: Embedder,
        thesaurus: Thesaurus | None = None,
    ):
        self.storage = storage
        self.embedder = embedder
        self.thesaurus = thesaurus or Thesaurus()

    def search(
        self,
        query: str,
        types: Iterable[SearchType] | None = None,
        limit: int = 20,
        client_id: str | None = None,
    ) -> list[SearchMatch]:
        """
        Searches clients and/or documents, returning the best `limit` matches
        across both, highest score first. Blank queries raise `ValueError`.
        """
        query = query.strip()
        if not query:
            raise ValueError("Query must not be blank.")
        if limit < 1:
            raise ValueError("Limit must be at least 1.")
        types = set(types) if types else set(SearchType)

        matches: list[SearchMatch] = []
        if SearchType.client in types:
            matches.extend(self.search_clients(query))
        if SearchType.document in types:
            matches.extend(
                self.search_documents(query, limit=limit, client_id=client_id)
            )
        return _ranked(matches)[:limit]

    def search_clients(self, query: str) -> list[ClientMatch]:
        ## common stop words like "the" are dropped. if the query consists only of stop words, we fall back to using them.
        query_terms = _dedupe(tokenize(query)) or _dedupe(
            tokenize(query, drop_stopwords=False)
        )
        whole = normalize(query)
        if not query_terms and not whole:
            return []

        matches = []
        # firstly find candidates using a broad loose match based on Trigram similarity
        # then score them based on query term matches, with explicit levels: 
        # exact 1.0 > prefix 0.9 > substring 0.8 > typo up to 0.7. It also reports matched_fields.
        for client in self.storage.find_client_candidates(query, CLIENT_CANDIDATES):
            fields = _client_fields(client)
            score, matched = (
                _score_terms(query_terms, fields) if query_terms else (0.0, set())
            )
            # The whole query with separators removed: "NevisWealth" is split
            # into "nevis" + "wealth" above, but as a whole it is exactly the
            # "neviswealth" token of the email domain.
            if whole and [whole] != query_terms:
                whole_score, whole_matched = _score_terms([whole], fields)
                if whole_score > score:
                    score, matched = whole_score, whole_matched
            if score >= MIN_CLIENT_SCORE:
                matches.append(
                    ClientMatch(
                        client=client,
                        score=round(score, 4),
                        matched_fields=[
                            f for f in CLIENT_FIELD_WEIGHTS if f in matched
                        ],
                    )
                )
        return _ranked(matches)

    def search_documents(
        self, query: str, limit: int = 20, client_id: str | None = None
    ) -> list[DocumentMatch]:
        """
        Hybrid document search, in four steps:

        1. Normalize the query into terms, and expand them with related domain
           phrases ("address proof" -> "utility bill", "bank statement", ...).
        2. Retrieve candidates from storage in one query: the documents with
           the passages closest in meaning to the query, plus those matching
           its words or the related phrases, each with its raw signals.
        3. Score each candidate (`score_document`) and drop weak ones.
        4. Explain each match: which terms and phrases it contains, and the
           passage that matched best.
        """
        query = query.strip()
        # Nothing searchable (only punctuation, e.g. "?!"): an empty result,
        # not an error.
        if not normalize(query):
            return []
        # Stemmed terms without stopwords. A query made only of stopwords
        # ("the") would leave nothing, so it falls back to keeping them.
        query_terms = _dedupe(terms(query)) or _dedupe(
            stem(t) for t in tokenize(query, drop_stopwords=False)
        )
        expansions = self.thesaurus.expand(query_terms)

        # More candidates than requested (x3): some fall below the minimum
        # score, and `search()` merges documents with clients before cutting
        # to `limit`.
        hits = self.storage.search_documents(
            embedding=self.embedder.embed_query(query),
            query=query,
            limit=limit * DOCUMENT_CANDIDATE_FACTOR,
            client_id=client_id,
            expansions=[e.phrase for e in expansions],
        )

        matches = []
        for hit in hits:
            details = score_document(hit)
            # Vector search always returns its nearest neighbours, related or
            # not; the minimum score is what makes "weather forecast" return
            # nothing.
            if details.total < MIN_DOCUMENT_SCORE:
                continue
            # `matched_terms` is computed here rather than in SQL: it is only
            # needed for the few documents returned. The document is tokenized
            # the same way as the query, so "bills" in the text matches "bill".
            document_terms = terms(f"{hit.document.title}\n{hit.document.content}")
            present = set(document_terms)
            matched = [t for t in query_terms if t in present] + [
                e.phrase for e in expansions if _contains(document_terms, e.terms)
            ]
            # Chunks are stored as "title\ntext"; return just the text.
            passage = hit.passage.split("\n", 1)[-1]
            matches.append(
                DocumentMatch(
                    document=hit.document,
                    score=details.total,
                    details=details,
                    matched_terms=matched,
                    passage=passage,
                )
            )
        return _ranked(matches)
