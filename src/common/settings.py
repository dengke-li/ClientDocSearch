from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Configuration settings for the application, read from `CLIENT_DOC_SEARCH_*`
    environment variables.

    Attributes:
        app_name: The name of the application.
        description: A description of the application.
        version: The deployed version (set from the image tag).
        debug: Whether the application is in debug mode or not.
        seed_data: Whether to load demo clients and documents on startup.
        database_url: Postgres (with pgvector) connection string.
        embedding_model: Hugging Face model id, as supported by fastembed.
        embedding_dimension: Vector size the model produces.
        embedding_query_prefix: Instruction prepended to queries (BGE models are
            trained with one for retrieval).
        embedding_cache_dir: Where downloaded models are cached.
        llm_base_url: Base URL of an OpenAI-compatible chat completions API
            (OpenAI, Azure OpenAI, Mistral, vLLM, Ollama, ...), e.g.
            `https://api.openai.com/v1`. Document summaries are disabled (503)
            unless this and `llm_model` are set. Document content is sent to
            this endpoint: use one approved for client data.
        llm_api_key: Bearer token for the endpoint, if it needs one.
        llm_model: Model name, e.g. `gpt-4o-mini`.
        llm_timeout: Seconds to wait for one LLM response.
    """

    model_config = SettingsConfigDict(
        case_sensitive=False, env_prefix="CLIENT_DOC_SEARCH_"
    )

    app_name: str = "client-doc-search"
    description: str = "Search API across clients and their documents."
    version: str = "dev"
    debug: bool = False
    seed_data: bool = False

    database_url: str = (
        "postgresql://postgres:postgres@localhost:5433/client_doc_search"
    )

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimension: int = 384
    embedding_query_prefix: str = (
        "Represent this sentence for searching relevant passages: "
    )
    embedding_cache_dir: str | None = None

    llm_base_url: str | None = None
    llm_api_key: SecretStr | None = None
    llm_model: str | None = None
    llm_timeout: float = 60.0

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and self.llm_model)
