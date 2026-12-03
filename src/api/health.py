from typing import Annotated

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel

from src.api.dependencies import get_llm
from src.services.ai.llm import LLMClient

router = APIRouter(prefix="/health", include_in_schema=False, tags=["health"])


class HealthStatus(BaseModel):
    status: bool
    # Whether an LLM endpoint is configured for document summaries.
    summaries: bool


@router.get("", status_code=status.HTTP_200_OK)
def health(llm: Annotated[LLMClient | None, Depends(get_llm)]) -> HealthStatus:
    return HealthStatus(status=True, summaries=llm is not None)
