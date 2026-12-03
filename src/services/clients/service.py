from src.models.client import Client
from src.models.errors import ConflictError, NotFoundError
from src.services.storage.service import StorageService


class ClientService:
    def __init__(self, storage: StorageService):
        self.storage = storage

    def create(
        self,
        first_name: str,
        last_name: str,
        email: str,
        description: str | None = None,
        social_links: list[str] | None = None,
    ) -> Client:
        if self.storage.get_client_by_email(email):
            raise ConflictError(f"A client with email {email} already exists.")
        client = Client(
            first_name=first_name,
            last_name=last_name,
            email=email,
            description=description,
            social_links=social_links or [],
        )
        return self.storage.add_client(client)

    def get(self, id: str) -> Client:
        client = self.storage.get_client(id)
        if client is None:
            raise NotFoundError("Client", id)
        return client

    def list(self) -> list[Client]:
        return self.storage.list_clients()
