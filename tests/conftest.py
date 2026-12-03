import os

import psycopg
import pytest
import sqlalchemy.exc
from fastapi.testclient import TestClient
from psycopg import sql

from src.api.app import app
from src.api.dependencies import get_embedder, get_llm, get_storage
from src.common.settings import Settings
from src.models.client import Client
from src.models.document import Document
from src.services.ai.embedding import FastEmbedEmbedder
from src.services.clients.service import ClientService
from src.services.documents.service import DocumentService
from src.services.documents.summary import Summarizer
from src.services.search.service import SearchService
from src.services.storage.service import PostgresStorageService
from tests.fakes import DIMENSION, FakeEmbedder, FakeLLM

# A dedicated database, so tests never wipe the development data.
TEST_DATABASE_URL = os.environ.get(
    "CLIENT_DOC_SEARCH_TEST_DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5433/client_doc_search_test",
)


def _create_database(url: str) -> None:
    conninfo = psycopg.conninfo.conninfo_to_dict(url)
    name = conninfo["dbname"]
    with psycopg.connect(
        psycopg.conninfo.make_conninfo(url, dbname="postgres"), autocommit=True
    ) as conn:
        exists = conn.execute(
            "SELECT 1 FROM pg_database WHERE datname = %s", (name,)
        ).fetchone()
        if not exists:
            conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))


@pytest.fixture(scope="session")
def postgres():
    try:
        _create_database(TEST_DATABASE_URL)
        storage = PostgresStorageService(TEST_DATABASE_URL, dimension=DIMENSION)
        storage.initialize()
    except (psycopg.OperationalError, sqlalchemy.exc.OperationalError) as exc:
        pytest.fail(
            f"Postgres is not reachable at {TEST_DATABASE_URL}. Run `just tests` "
            f"(starts it with docker compose) or `just db`.\n{exc}",
            pytrace=False,
        )
    yield storage
    storage.close()


@pytest.fixture
def storage(postgres) -> PostgresStorageService:
    postgres.truncate()
    return postgres


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def llm() -> FakeLLM | None:
    """The LLM for summaries. Override with None to test "not configured"."""
    return FakeLLM()


@pytest.fixture
def client_service(storage) -> ClientService:
    return ClientService(storage)


@pytest.fixture
def document_service(storage, embedder, llm) -> DocumentService:
    return DocumentService(storage, embedder, Summarizer(llm) if llm else None)


@pytest.fixture
def search_service(storage, embedder) -> SearchService:
    return SearchService(storage, embedder)


@pytest.fixture(scope="session")
def model_embedder() -> FastEmbedEmbedder:
    """The real Hugging Face model (downloaded on first use, then cached)."""
    settings = Settings()
    embedder = FastEmbedEmbedder(
        settings.embedding_model,
        settings.embedding_dimension,
        query_prefix=settings.embedding_query_prefix,
        cache_dir=settings.embedding_cache_dir,
    )
    embedder.warm_up()
    return embedder


@pytest.fixture
def api(storage, embedder, llm):
    """An HTTP client whose app uses the test database and fakes."""
    app.dependency_overrides[get_storage] = lambda: storage
    app.dependency_overrides[get_embedder] = lambda: embedder
    app.dependency_overrides[get_llm] = lambda: llm
    with TestClient(app) as http:
        yield http
    app.dependency_overrides.clear()


@pytest.fixture
def john(client_service) -> Client:
    return client_service.create(
        first_name="John",
        last_name="Doe",
        email="john.doe@neviswealth.com",
        description="Entrepreneur relocating to Geneva.",
        social_links=["https://www.linkedin.com/in/johndoe"],
    )


@pytest.fixture
def maria(client_service) -> Client:
    return client_service.create(
        first_name="Maria",
        last_name="Garcia",
        email="maria.garcia@alpinecapital.ch",
        description="Retired surgeon with a conservative risk profile.",
    )


DOCUMENTS = {
    "utility_bill": (
        "john",
        "Electricity invoice",
        "Utility bill for 12 Rue du Lac, Geneva. Amount due CHF 84.20.",
    ),
    "passport": (
        "john",
        "Passport scan",
        "Swiss passport of John Doe, valid until 2029.",
    ),
    "proof_of_address": (
        "maria",
        "Proof of address",
        "Certificate confirming the address of Maria Garcia in Zurich.",
    ),
    "fund_report": (
        "maria",
        "Fund performance",
        "Quarterly report on equity funds. Returns were 4% this quarter.",
    ),
}


def create_documents(service: DocumentService, owners: dict[str, Client]):
    return {
        key: service.create(owners[owner].id, title, content)
        for key, (owner, title, content) in DOCUMENTS.items()
    }


@pytest.fixture
def documents(document_service, john, maria) -> dict[str, Document]:
    return create_documents(document_service, {"john": john, "maria": maria})
