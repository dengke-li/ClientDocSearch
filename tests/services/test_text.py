import pytest

from src.services.search.text import normalize, stem, terms, tokenize


@pytest.mark.parametrize(
    "text,expected",
    [
        ("NevisWealth", ["nevis", "wealth"]),
        ("john.doe@neviswealth.com", ["john", "doe", "neviswealth", "com"]),
        ("HTMLParser", ["html", "parser"]),
        ("Zürich", ["zurich"]),
        ("proof of the address", ["proof", "address"]),
        ("", []),
        ("!!! ???", []),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


def test_tokenize_keeps_stopwords_on_request():
    assert tokenize("the end", drop_stopwords=False) == ["the", "end"]


@pytest.mark.parametrize(
    "token,expected",
    [
        ("bills", "bill"),
        ("utilities", "utility"),
        ("addresses", "address"),
        ("address", "address"),
        ("matches", "match"),
        ("taxes", "tax"),
        ("status", "status"),
        ("analysis", "analysis"),
        ("ids", "ids"),  # too short to stem safely
        ("2024", "2024"),
    ],
)
def test_stem(token, expected):
    assert stem(token) == expected


def test_normalize_drops_separators_and_case():
    assert normalize("Nevis-Wealth.COM") == "neviswealthcom"


def test_terms_are_order_preserving_stems():
    assert terms("Utility Bills and Proofs of Address") == [
        "utility",
        "bill",
        "proof",
        "address",
    ]
