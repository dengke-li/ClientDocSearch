import pytest

from src.models.errors import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    UpstreamError,
)
from src.services.documents.service import DocumentService
from src.services.documents.summary import Summarizer
from tests.fakes import FakeLLM


class TestClientService:
    def test_create_and_get(self, client_service, john):
        assert client_service.get(john.id) == john
        assert client_service.list() == [john]

    @pytest.mark.parametrize(
        "email", ["john.doe@neviswealth.com", "John.Doe@NevisWealth.com"]
    )
    def test_duplicate_email_conflicts(self, client_service, john, email):
        with pytest.raises(ConflictError):
            client_service.create(first_name="J", last_name="D", email=email)

    def test_get_unknown(self, client_service):
        with pytest.raises(NotFoundError):
            client_service.get("missing")


class TestDocumentService:
    def test_create_for_unknown_client(self, document_service):
        with pytest.raises(NotFoundError):
            document_service.create("missing", "Title", "Content")

    def test_list_for_client_is_scoped_and_ordered(
        self, document_service, documents, john
    ):
        listed = document_service.list_for_client(john.id)
        assert [d.id for d in listed] == [
            documents["utility_bill"].id,
            documents["passport"].id,
        ]

    def test_list_for_unknown_client(self, document_service):
        with pytest.raises(NotFoundError):
            document_service.list_for_client("missing")

    def test_get_unknown(self, document_service):
        with pytest.raises(NotFoundError):
            document_service.get("missing")

    def test_summary_is_generated_once(self, document_service, documents, llm):
        id = documents["utility_bill"].id
        first = document_service.summarize(id)
        assert first.document_id == id
        assert first.model == "fake-llm"
        assert first.summary.startswith("Summary of: Utility bill")
        assert len(llm.calls) == 1

        assert document_service.summarize(id) == first
        assert len(llm.calls) == 1  # served from storage

    def test_summary_is_regenerated_for_another_model(
        self, storage, embedder, documents
    ):
        id = documents["utility_bill"].id
        for model in ["model-a", "model-b"]:
            service = DocumentService(storage, embedder, Summarizer(FakeLLM(model)))
            assert service.summarize(id).model == model

    def test_summary_of_unknown_document(self, document_service):
        with pytest.raises(NotFoundError):
            document_service.summarize("missing")

    def test_summary_failure_stores_nothing(self, storage, embedder, documents):
        id = documents["utility_bill"].id
        failing = FakeLLM(error=UpstreamError("down"))
        service = DocumentService(storage, embedder, Summarizer(failing))
        with pytest.raises(UpstreamError):
            service.summarize(id)
        assert storage.get_summary(id, failing.model) is None

    @pytest.mark.parametrize("llm", [None])
    def test_summaries_unavailable_without_llm(self, document_service, documents):
        with pytest.raises(ServiceUnavailableError, match="LLM_BASE_URL"):
            document_service.summarize(documents["utility_bill"].id)
