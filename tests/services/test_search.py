import pytest

from src.models.search import ClientMatch, DocumentMatch, SearchType
from src.services.search.service import SearchService


def client_emails(matches) -> list[str]:
    return [m.client.email for m in matches if isinstance(m, ClientMatch)]


def document_titles(matches) -> list[str]:
    return [m.document.title for m in matches if isinstance(m, DocumentMatch)]


class TestClientSearch:
    @pytest.mark.parametrize(
        "query",
        [
            "NevisWealth",
            "neviswealth",
            "NEVISWEALTH",
            "nevis wealth",
            "neviswealth.com",
            "john.doe@neviswealth.com",
        ],
    )
    def test_matches_email_domain(self, search_service, john, maria, query):
        matches = search_service.search_clients(query)
        assert client_emails(matches) == [john.email]
        assert "email" in matches[0].matched_fields

    def test_exact_domain_match_scores_top(self, search_service, john):
        [match] = search_service.search_clients("NevisWealth")
        assert match.score == 1.0

    @pytest.mark.parametrize("query", ["John", "doe", "John Doe", "jo"])
    def test_matches_name(self, search_service, john, maria, query):
        matches = search_service.search_clients(query)
        assert client_emails(matches)[0] == john.email
        assert "name" in matches[0].matched_fields

    def test_matches_description(self, search_service, john, maria):
        matches = search_service.search_clients("surgeon")
        assert client_emails(matches) == [maria.email]
        assert matches[0].matched_fields == ["description"]

    @pytest.mark.parametrize("query", ["linkedin", "https", "www"])
    def test_does_not_search_social_links(self, search_service, john, maria, query):
        assert search_service.search_clients(query) == []

    @pytest.mark.parametrize("query", ["Jon", "Garcai", "nevisweath"])
    def test_tolerates_typos(self, search_service, john, maria, query):
        assert search_service.search_clients(query)

    def test_typo_scores_below_exact_match(self, search_service, john):
        [exact] = search_service.search_clients("John")
        [typo] = search_service.search_clients("Jon")
        assert typo.score < exact.score

    def test_no_match(self, search_service, john, maria):
        assert search_service.search_clients("Rothschild") == []

    def test_no_clients(self, search_service):
        assert search_service.search_clients("NevisWealth") == []

    def test_partial_multi_word_match_ranks_below_full(
        self, search_service, client_service, john
    ):
        john_smith = client_service.create(
            first_name="John", last_name="Smith", email="js@example.com"
        )
        matches = search_service.search_clients("John Smith")
        assert client_emails(matches) == [john_smith.email, john.email]
        assert matches[0].score > matches[1].score

    def test_stopword_only_query_still_searches(self, search_service, client_service):
        client_service.create(first_name="Will", last_name="Can", email="w@x.io")
        assert search_service.search_clients("will")


class TestDocumentSearch:
    def test_address_proof_finds_utility_bill(self, search_service, documents):
        matches = search_service.search_documents("address proof")
        titles = document_titles(matches)
        assert documents["utility_bill"].title in titles
        assert documents["proof_of_address"].title in titles
        assert documents["fund_report"].title not in titles
        utility = next(m for m in matches if m.document.title == "Electricity invoice")
        assert utility.matched_terms == ["utility bill"]

    def test_literal_match_ranks_above_synonym(self, search_service, documents):
        matches = sorted(
            search_service.search_documents("address proof"), key=lambda m: -m.score
        )
        assert matches[0].document.id == documents["proof_of_address"].id

    def test_identity_concept(self, search_service, documents):
        matches = search_service.search_documents("identity document")
        assert document_titles(matches) == ["Passport scan"]

    def test_plain_term_search(self, search_service, documents):
        matches = search_service.search_documents("funds")
        assert document_titles(matches) == ["Fund performance"]
        assert matches[0].matched_terms == ["fund"]

    def test_title_is_searched(self, search_service, documents):
        assert document_titles(search_service.search_documents("invoice")) == [
            "Electricity invoice"
        ]

    def test_synonym_terms_must_be_contiguous(
        self, search_service, document_service, john
    ):
        document_service.create(
            john.id, "Misc", "The utility company sent a bill reminder."
        )
        assert search_service.search_documents("address proof") == []

    def test_no_match(self, search_service, documents):
        assert search_service.search_documents("cryptocurrency") == []

    def test_no_documents(self, search_service, john):
        assert search_service.search_documents("address proof") == []

    def test_restricted_to_client(self, search_service, documents, maria):
        matches = search_service.search_documents("address proof", client_id=maria.id)
        assert {m.document.client_id for m in matches} == {maria.id}

    def test_scores_are_normalised(self, search_service, documents):
        for match in search_service.search_documents("address proof utility bill"):
            assert 0 < match.score < 1

    def test_synonym_only_match_has_only_synonym_signal(
        self, search_service, documents
    ):
        [utility] = [
            m
            for m in search_service.search_documents("address proof")
            if m.document.id == documents["utility_bill"].id
        ]
        assert utility.details.keyword == 0
        assert utility.details.synonyms > 0
        assert utility.score == utility.details.total

    def test_passage_is_best_matching_chunk_without_title(
        self, search_service, document_service, john
    ):
        filler = " ".join(f"Paragraph {i} about equity allocation." for i in range(60))
        document_service.create(
            john.id,
            "Annual review",
            f"{filler} The client asked about cryptocurrency custody. {filler}",
        )
        [match] = search_service.search_documents("cryptocurrency custody")
        assert "cryptocurrency custody" in match.passage
        assert not match.passage.startswith("Annual review")
        assert len(match.passage) < len(match.document.content)

    def test_limit_caps_candidates(self, search_service, document_service, john):
        for i in range(5):
            document_service.create(john.id, f"Invoice {i}", "Utility bill.")
        assert len(search_service.search("utility bill", limit=2)) == 2


class TestSearch:
    def test_mixed_results_sorted_by_score(self, search_service, documents):
        matches = search_service.search("John passport")
        assert client_emails(matches) and document_titles(matches)
        scores = [m.score for m in matches]
        assert scores == sorted(scores, reverse=True)

    def test_type_filter(self, search_service, documents):
        clients_only = search_service.search("John passport", types=[SearchType.client])
        assert all(isinstance(m, ClientMatch) for m in clients_only)
        docs_only = search_service.search("John passport", types=[SearchType.document])
        assert docs_only and all(isinstance(m, DocumentMatch) for m in docs_only)

    def test_limit(self, search_service, documents):
        assert len(search_service.search("address proof John", limit=1)) == 1

    @pytest.mark.parametrize("query", ["", "   "])
    def test_blank_query_is_rejected(self, search_service, query):
        with pytest.raises(ValueError):
            search_service.search(query)

    def test_invalid_limit_is_rejected(self, search_service):
        with pytest.raises(ValueError):
            search_service.search("x", limit=0)

    def test_punctuation_only_query_returns_nothing(self, search_service, documents):
        assert search_service.search("?!") == []

    def test_is_deterministic(self, storage, embedder, documents):
        first = SearchService(storage, embedder).search("address proof John")
        second = SearchService(storage, embedder).search("address proof John")
        assert first == second
