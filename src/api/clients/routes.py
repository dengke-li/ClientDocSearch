import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from src.api.clients.models import ClientOutput, CreateClientInput
from src.api.dependencies import get_client_service
from src.api.errors import error_responses
from src.services.clients.service import ClientService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/clients", tags=["clients"])

Service = Annotated[ClientService, Depends(get_client_service)]


@router.post(
    "",
    status_code=status.HTTP_201_CREATED,
    responses=error_responses(status.HTTP_409_CONFLICT),
    summary="Create a client",
)
def create_client(
    input: CreateClientInput, service: Service, response: Response
) -> ClientOutput:
    """Creates a client. Emails are unique (case-insensitively): a duplicate
    returns `409 Conflict`."""
    client = service.create(**input.model_dump())
    logger.info(f"Created client {client.id}.")
    response.headers["Location"] = f"/clients/{client.id}"
    return ClientOutput.model_validate(client)


@router.get("", summary="List clients")
def list_clients(service: Service) -> list[ClientOutput]:
    return [ClientOutput.model_validate(c) for c in service.list()]


@router.get(
    "/{id}",
    responses=error_responses(status.HTTP_404_NOT_FOUND),
    summary="Get a client",
)
def get_client(id: str, service: Service) -> ClientOutput:
    return ClientOutput.model_validate(service.get(id))
