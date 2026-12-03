import pytest

from src.models.document import Document
from src.services.search.service import (
    MIN_DOCUMENT_SCORE,
    SIMILARITY_CEILING,
    SIMILARITY_FLOOR,
    score_document,
)
from src.services.storage.service import DocumentHit

DOCUMENT = Document(client_id="c", title="t", content="c")


def hit(semantic=0.0, keyword=0.0, synonym=0.0) -> DocumentHit:
    return DocumentHit(
        document=DOCUMENT,
        semantic=semantic,
        keyword=keyword,
        synonym=synonym,
        passage="",
    )


def test_no_signal_scores_zero():
    assert score_document(hit(semantic=SIMILARITY_FLOOR)).total == 0


@pytest.mark.parametrize(
    "similarity,expected",
    [(-1.0, 0.0), (SIMILARITY_FLOOR, 0.0), (SIMILARITY_CEILING, 1.0), (1.0, 1.0)],
)
def test_semantic_is_rescaled_and_clamped(similarity, expected):
    assert score_document(hit(semantic=similarity)).semantic == expected


def test_keyword_rank_saturates_below_one():
    low, high = score_document(hit(keyword=0.1)), score_document(hit(keyword=10))
    assert 0 < low.keyword < high.keyword < 1


def test_synonyms_weigh_less_than_own_words():
    assert (
        score_document(hit(synonym=0.4)).total < score_document(hit(keyword=0.4)).total
    )


def test_signals_reinforce_each_other():
    alone = score_document(hit(keyword=0.4)).total
    both = score_document(hit(keyword=0.4, semantic=0.7)).total
    assert alone < both < 1


def test_one_strong_signal_is_enough_to_match():
    assert score_document(hit(synonym=0.4)).total > MIN_DOCUMENT_SCORE
    assert score_document(hit(semantic=0.7)).total > MIN_DOCUMENT_SCORE
