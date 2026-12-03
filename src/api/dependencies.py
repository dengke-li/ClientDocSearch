from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from src.common.settings import Settings
from src.services.ai.embedding import Embedder, FastEmbedEmbedder
from src.services.ai.llm import LLMClient, OpenAICompatibleClient
from src.services.clients.service import ClientService
from src.services.documents.service import DocumentService
from src.services.documents.summary import Summarizer
from src.services.search.service import SearchService
from src.services.storage.service import PostgresStorageService, StorageService


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_storage() -> StorageService:
    """The process-wide storage; initialized on startup. Tests override it."""
    settings = get_settings()
    return PostgresStorageService(
        settings.database_url, dimension=settings.embedding_dimension
    )


@lru_cache
def get_embedder() -> Embedder:
    """The process-wide embedding model; loaded on startup. Tests override it."""
    settings = get_settings()
    return FastEmbedEmbedder(
        settings.embedding_model,
        settings.embedding_dimension,
        query_prefix=settings.embedding_query_prefix,
        cache_dir=settings.embedding_cache_dir,
    )


@lru_cache
def get_llm() -> LLMClient | None:
    """The LLM used for summaries, or None if not configured. Tests override it."""
    settings = get_settings()
    if not settings.llm_configured:
        return None
    return OpenAICompatibleClient(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key.get_secret_value()
        if settings.llm_api_key
        else None,
        timeout=settings.llm_timeout,
    )


Storage = Annotated[StorageService, Depends(get_storage)]
EmbedderDependency = Annotated[Embedder, Depends(get_embedder)]
LLM = Annotated[LLMClient | None, Depends(get_llm)]


def get_client_service(storage: Storage) -> ClientService:
    return ClientService(storage)


def get_document_service(
    storage: Storage, embedder: EmbedderDependency, llm: LLM
) -> DocumentService:
    return DocumentService(storage, embedder, Summarizer(llm) if llm else None)


def get_search_service(storage: Storage, embedder: EmbedderDependency) -> SearchService:
    return SearchService(storage, embedder)
