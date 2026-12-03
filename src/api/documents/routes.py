import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from src.api.dependencies import get_document_service
from src.api.documents.models import (
    CreateDocumentInput,
    DocumentOutput,
    DocumentSummaryOutput,
)
from src.api.errors import error_responses
from src.services.documents.service import DocumentService

logger = logging.getLogger(__name__)
router = APIRouter(tags=["documents"])

Service = Annotated[DocumentService, Depends(get_document_service)]


@router.post(
    "/clients/{id}/documents",
    status_code=status.HTTP_201_CREATED,
    responses=error_responses(status.HTTP_404_NOT_FOUND),
    summary="Create a document for a client",
)
def create_document(
    id: str, input: CreateDocumentInput, service: Service, response: Response
) -> DocumentOutput:
    """Attaches a document to the client `id`; `404` if the client does not
    exist."""
    document = service.create(client_id=id, **input.model_dump())
    logger.info(f"Created document {document.id} for client {id}.")
    response.headers["Location"] = f"/documents/{document.id}"
    return DocumentOutput.model_validate(document)


@router.get(
    "/clients/{id}/documents",
    responses=error_responses(status.HTTP_404_NOT_FOUND),
    summary="List a client's documents",
)
def list_client_documents(id: str, service: Service) -> list[DocumentOutput]:
    return [DocumentOutput.model_validate(d) for d in service.list_for_client(id)]


@router.get(
    "/documents/{id}",
    responses=error_responses(status.HTTP_404_NOT_FOUND),
    summary="Get a document",
)
def get_document(id: str, service: Service) -> DocumentOutput:
    return DocumentOutput.model_validate(service.get(id))


@router.get(
    "/documents/{id}/summary",
    responses=error_responses(
        status.HTTP_404_NOT_FOUND,
        status.HTTP_502_BAD_GATEWAY,
        status.HTTP_503_SERVICE_UNAVAILABLE,
        status.HTTP_504_GATEWAY_TIMEOUT,
    ),
    summary="Summarize a document",
)
def summarize_document(id: str, service: Service) -> DocumentSummaryOutput:
    """
    A short summary of the document, written by the configured LLM. The first
    request generates it (this can take a few seconds, longer for very long
    documents); later requests return the stored summary.

    - `503` if no LLM endpoint is configured, or the LLM is rate-limited
      (with `Retry-After` when the LLM provides one).
    - `502` if the LLM endpoint fails, `504` if it times out.
    """
    return DocumentSummaryOutput.model_validate(service.summarize(id))
