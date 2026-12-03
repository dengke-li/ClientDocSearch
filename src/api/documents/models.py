from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CreateDocumentInput(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "title": "Utility bill - March 2024",
                "content": "Electricity bill for 12 Lake Street, Geneva. "
                "Amount due: CHF 84.20.",
            }
        }
    )

    title: Annotated[NonEmpty, Field(max_length=300)]
    content: Annotated[NonEmpty, Field(max_length=1_000_000)]


class DocumentOutput(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str = Field(
        json_schema_extra={"example": "5d1e0c7a-3b8e-4f5c-8d0e-2a6b9c1d4e7f"}
    )
    client_id: str = Field(
        json_schema_extra={"example": "0b9f2d5e-8f7e-4c1b-9a43-1f1c7e3c2a10"}
    )
    title: str = Field(json_schema_extra={"example": "Utility bill - March 2024"})
    content: str
    created_at: datetime


class DocumentSummaryOutput(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: str
    summary: str = Field(
        description="Summary written by the configured LLM: document type, whom "
        "it concerns and key facts, in 2-4 sentences.",
        json_schema_extra={
            "example": "Electricity bill for 12 Lake Street, Geneva, issued to "
            "John Doe for March 2024; amount due CHF 84.20."
        },
    )
    model: str = Field(
        description="The LLM that wrote the summary.",
        json_schema_extra={"example": "gpt-4o-mini"},
    )
    created_at: datetime = Field(
        description="When the summary was generated. Summaries are generated on "
        "the first request and then reused."
    )
