import pytest
from sqlalchemy import func, select

from src.models.client import Client
from src.models.document import DocumentSummary
from src.models.errors import ConflictError
from src.services.documents.chunking import chunk_document
from src.services.storage.tables import ChunkRow


class TestClients:
    def test_unique_email_is_enforced_by_the_database(self, storage, john):
        # Bypasses the service's pre-check, as a concurrent request would.
        duplicate = Client(first_name="J", last_name="D", email=john.email.upper())
        with pytest.raises(ConflictError):
            storage.add_client(duplicate)

    def test_round_trip(self, storage, john):
        assert storage.get_client(john.id) == john
        assert storage.get_client_by_email(" JOHN.DOE@NEVISWEALTH.COM ") == john

    @pytest.mark.parametrize(
        "id", ["missing", "", "00000000-0000-0000-0000-000000000000"]
    )
    def test_unknown_or_malformed_id(self, storage, id):
        assert storage.get_client(id) is None
        assert storage.get_document(id) is None
        assert storage.list_documents(client_id=id) == []

    @pytest.mark.parametrize(
        "query", ["NevisWealth", "nevis wealth", "Jon", "Garcai", "surgeon", "jo"]
    )
    def test_trigram_candidates(self, storage, john, maria, query):
        assert storage.find_client_candidates(query, limit=10)

    def test_candidates_exclude_unrelated(self, storage, john, maria):
        assert storage.find_client_candidates("Rothschild", limit=10) == []

    def test_like_wildcards_in_query_are_literal(self, storage, john, maria):
        assert storage.find_client_candidates("%%%", limit=10) == []
        assert storage.find_client_candidates("___", limit=10) == []


class TestDocuments:
    def test_chunks_are_stored_per_document(self, storage, document_service, john):
        content = " ".join(f"Sentence {i} of a long report." for i in range(200))
        document = document_service.create(john.id, "Report", content)
        query = select(func.count()).where(ChunkRow.document_id == document.id)
        with storage.session() as session:
            count = session.scalar(query)
        assert count == len(chunk_document("Report", content)) > 1

    def test_search_returns_each_document_once(
        self, storage, document_service, embedder, john
    ):
        content = " ".join("Utility bill paid." for _ in range(300))
        document = document_service.create(john.id, "Bills", content)
        hits = storage.search_documents(
            embedding=embedder.embed_query("utility bill"),
            query="utility bill",
            limit=10,
        )
        assert [h.document.id for h in hits] == [document.id]
        assert hits[0].keyword > 0

    def test_synonym_phrases_must_be_exact(
        self, storage, document_service, embedder, john
    ):
        document_service.create(john.id, "Misc", "The utility sent a bill.")
        [hit] = storage.search_documents(
            embedding=embedder.embed_query("x"),
            query="x",
            limit=10,
            expansions=["utility bill"],
        )
        assert hit.synonym == 0

    def test_stopword_only_query_and_no_expansions(self, storage, documents, embedder):
        # Must not raise on an empty tsquery; vector candidates still come back.
        hits = storage.search_documents(
            embedding=embedder.embed_query("the"), query="the", limit=10
        )
        assert all(h.keyword == 0 and h.synonym == 0 for h in hits)


class TestSummaries:
    def test_first_writer_wins(self, storage, documents):
        id = documents["passport"].id
        first = storage.add_summary(
            DocumentSummary(document_id=id, summary="A", model="m")
        )
        second = storage.add_summary(
            DocumentSummary(document_id=id, summary="B", model="m")
        )
        assert second == first
        assert storage.get_summary(id, "m").summary == "A"
        assert storage.get_summary(id, "other") is None

    def test_unknown_or_malformed_document(self, storage):
        assert storage.get_summary("missing", "m") is None
        assert storage.get_summary("00000000-0000-0000-0000-000000000000", "m") is None
