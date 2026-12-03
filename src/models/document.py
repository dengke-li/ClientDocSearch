from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field


class Document(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    client_id: str
    title: str
    content: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DocumentSummary(BaseModel):
    document_id: str
    summary: str
    # The LLM that wrote it; summaries are stored per model.
    model: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
