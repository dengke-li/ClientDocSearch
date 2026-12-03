from typing import Annotated, Literal

from pydantic import BaseModel, Field

from src.api.clients.models import ClientOutput
from src.api.documents.models import DocumentOutput

Score = Annotated[
    float,
    Field(
        ge=0,
        le=1,
        description="Relevance in [0, 1]; results are sorted by it, descending.",
        json_schema_extra={"example": 0.92},
    ),
]


class ClientSearchResult(BaseModel):
    type: Literal["client"] = "client"
    score: Score
    matched_fields: list[str] = Field(
        description="Client fields the query matched.",
        json_schema_extra={"example": ["email"]},
    )
    client: ClientOutput


Signal = Annotated[float, Field(ge=0, le=1)]


class ScoreDetailsOutput(BaseModel):
    semantic: Signal = Field(
        description="Meaning-based similarity of the best-matching passage "
        "(embeddings), rescaled to [0, 1].",
        json_schema_extra={"example": 0.0},
    )
    keyword: Signal = Field(
        description="Full-text match of the query's own words.",
        json_schema_extra={"example": 0.0},
    )
    synonyms: Signal = Field(
        description="Full-text match of related phrases, e.g. `utility bill` "
        "for `address proof`.",
        json_schema_extra={"example": 0.67},
    )


class DocumentSearchResult(BaseModel):
    type: Literal["document"] = "document"
    score: Score
    score_details: ScoreDetailsOutput = Field(
        description="The signals combined into `score`."
    )
    matched_terms: list[str] = Field(
        description="Query terms found in the document, plus related phrases "
        "(synonyms) that matched.",
        json_schema_extra={"example": ["utility bill"]},
    )
    passage: str = Field(
        description="The part of the document most similar to the query.",
        json_schema_extra={"example": "Utility bill for 12 Rue du Lac, Geneva."},
    )
    document: DocumentOutput


SearchResult = Annotated[
    ClientSearchResult | DocumentSearchResult, Field(discriminator="type")
]
