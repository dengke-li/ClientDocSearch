"""
End-to-end search with the real Hugging Face embedding model (downloaded on
first run). These pin down behaviour the fake embedder cannot: meaning-based
matches with no shared words, and the similarity calibration.
"""

import pytest

from src.services.documents.service import DocumentService
from src.services.search.service import SearchService
from tests.conftest import create_documents


@pytest.fixture
def semantic_search(storage, model_embedder, john, maria) -> SearchService:
    create_documents(
        DocumentService(storage, model_embedder), {"john": john, "maria": maria}
    )
    return SearchService(storage, model_embedder)


def titles(matches) -> list[str]:
    return [m.document.title for m in matches]


def test_address_proof_finds_utility_bill(semantic_search):
    matches = semantic_search.search_documents("address proof")
    assert titles(matches)[0] == "Proof of address"
    assert "Electricity invoice" in titles(matches)
    assert "Fund performance" not in titles(matches)


def test_meaning_without_shared_words(semantic_search):
    # No word in common with "Quarterly report on equity funds. Returns..."
    matches = semantic_search.search_documents("stock market gains")
    assert titles(matches)[:1] == ["Fund performance"]
    assert matches[0].details.keyword == 0
    assert matches[0].details.semantic > 0


@pytest.mark.parametrize("query", ["cryptocurrency", "weather forecast", "lunch menu"])
def test_unrelated_queries_return_nothing(semantic_search, query):
    assert semantic_search.search_documents(query) == []


def test_embedding_dimension_matches_schema(model_embedder, storage):
    assert len(model_embedder.embed_query("x")) == storage.dimension
