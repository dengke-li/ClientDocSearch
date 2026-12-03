from dataclasses import dataclass, field
from enum import StrEnum

from src.models.client import Client
from src.models.document import Document


class SearchType(StrEnum):
    client = "client"
    document = "document"


@dataclass(frozen=True)
class ClientMatch:
    client: Client
    score: float
    matched_fields: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ScoreDetails:
    """A document's score and the [0, 1] signals it combines."""

    total: float
    semantic: float
    keyword: float
    synonyms: float


@dataclass(frozen=True)
class DocumentMatch:
    document: Document
    score: float
    details: ScoreDetails
    matched_terms: list[str] = field(default_factory=list)
    # The chunk of the document most similar to the query.
    passage: str = ""


type SearchMatch = ClientMatch | DocumentMatch
