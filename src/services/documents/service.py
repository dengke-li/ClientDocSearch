from src.models.document import Document, DocumentSummary
from src.models.errors import NotFoundError, ServiceUnavailableError
from src.services.ai.embedding import Embedder
from src.services.documents.chunking import chunk_document
from src.services.documents.summary import Summarizer
from src.services.storage.service import StorageService, StoredChunk

SUMMARIES_NOT_CONFIGURED = (
    "Document summaries are not available: no LLM endpoint is configured "
    "(set CLIENT_DOC_SEARCH_LLM_BASE_URL and CLIENT_DOC_SEARCH_LLM_MODEL)."
)


class DocumentService:
    def __init__(
        self,
        storage: StorageService,
        embedder: Embedder,
        summarizer: Summarizer | None = None,
    ):
        self.storage = storage
        self.embedder = embedder
        # None when no LLM endpoint is configured: summaries are unavailable.
        self.summarizer = summarizer

    def _ensure_client(self, client_id: str) -> None:
        if self.storage.get_client(client_id) is None:
            raise NotFoundError("Client", client_id)

    def create(self, client_id: str, title: str, content: str) -> Document:
        """Stores the document with one embedding per chunk of its content."""
        self._ensure_client(client_id)
        document = Document(client_id=client_id, title=title, content=content)
        chunks = chunk_document(title, content)
        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        return self.storage.add_document(
            document,
            [
                StoredChunk(index=c.index, text=c.text, embedding=e)
                for c, e in zip(chunks, embeddings, strict=True)
            ],
        )

    def get(self, id: str) -> Document:
        document = self.storage.get_document(id)
        if document is None:
            raise NotFoundError("Document", id)
        return document

    def list_for_client(self, client_id: str) -> list[Document]:
        self._ensure_client(client_id)
        return self.storage.list_documents(client_id=client_id)

    def summarize(self, id: str) -> DocumentSummary:
        """
        The document's LLM summary: generated on the first request, then served
        from storage (documents never change).
        """
        if self.summarizer is None:
            raise ServiceUnavailableError(SUMMARIES_NOT_CONFIGURED)
        document = self.get(id)
        stored = self.storage.get_summary(document.id, self.summarizer.model)
        if stored is not None:
            return stored
        summary = self.summarizer.summarize(document.title, document.content)
        return self.storage.add_summary(
            DocumentSummary(
                document_id=document.id, summary=summary, model=self.summarizer.model
            )
        )
