import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from urllib.parse import urlsplit

from fastapi import FastAPI

from src.api.clients.routes import router as clients_router
from src.api.dependencies import get_embedder, get_llm, get_settings, get_storage
from src.api.documents.routes import router as documents_router
from src.api.errors import register_exception_handlers
from src.api.health import router as health_router
from src.api.search.routes import router as search_router
from src.common.logging import setup_logger
from src.common.seed import seed
from src.services.ai.embedding import FastEmbedEmbedder
from src.services.ai.llm import OpenAICompatibleClient
from src.services.documents.service import DocumentService
from src.services.storage.service import PostgresStorageService

settings = get_settings()
setup_logger(settings)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Resolve through the overrides, so tests can swap in their own instances.
    def resolve[T](dependency: Callable[[], T]) -> T:
        return app.dependency_overrides.get(dependency, dependency)()

    storage, embedder = resolve(get_storage), resolve(get_embedder)
    if isinstance(storage, PostgresStorageService):
        storage.initialize()
    if isinstance(embedder, FastEmbedEmbedder):
        # Load the model now rather than on the first request.
        embedder.warm_up()
    llm = resolve(get_llm)
    if isinstance(llm, OpenAICompatibleClient):
        # Document content leaves the service: make the destination visible.
        host = urlsplit(llm.url).netloc
        logger.info(f"Document summaries enabled: model {llm.model} at {host}.")
    elif llm is None:
        logger.info("Document summaries disabled: no LLM endpoint configured.")
    if settings.seed_data:
        seed(storage, DocumentService(storage, embedder))
    yield
    # Overridden dependencies belong to whoever provided them (e.g. a test).
    if get_storage not in app.dependency_overrides and isinstance(
        storage, PostgresStorageService
    ):
        storage.close()
    if get_llm not in app.dependency_overrides and llm is not None:
        llm.close()


app = FastAPI(
    title=settings.app_name,
    description=settings.description,
    version=settings.version,
    debug=settings.debug,
    lifespan=lifespan,
    openapi_tags=[
        {"name": "clients", "description": "Create and read clients."},
        {"name": "documents", "description": "Create, read and summarize documents."},
        {"name": "search", "description": "Search across clients and documents."},
    ],
)
register_exception_handlers(app)
app.include_router(health_router)
app.include_router(clients_router)
app.include_router(documents_router)
app.include_router(search_router)
