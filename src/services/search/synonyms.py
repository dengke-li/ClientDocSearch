"""
Domain thesaurus used to expand document search queries.

Each concept groups phrases that a wealth-management user would consider
interchangeable when looking for a document: searching for any phrase of a
concept also surfaces documents mentioning the others (e.g. "address proof"
finds a "utility bill").

Phrases are compared after tokenization, stopword removal and stemming, so
"proof of address" and "address proof" are the same phrase.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from src.services.search.text import terms

CONCEPTS: tuple[tuple[str, ...], ...] = (
    (
        "proof of address",
        "proof of residence",
        "utility bill",
        "electricity bill",
        "gas bill",
        "water bill",
        "phone bill",
        "internet bill",
        "council tax",
        "bank statement",
        "tenancy agreement",
        "lease agreement",
        "rental agreement",
    ),
    (
        "proof of identity",
        "identity document",
        "id document",
        "id card",
        "identity card",
        "passport",
        "driving licence",
        "driver license",
        "drivers license",
    ),
    (
        "proof of income",
        "payslip",
        "pay slip",
        "salary statement",
        "employment contract",
        "tax return",
        "income statement",
    ),
    (
        "proof of wealth",
        "source of wealth",
        "source of funds",
        "net worth statement",
        "inheritance",
        "sale of business",
    ),
    ("tax return", "tax declaration", "tax assessment", "tax filing"),
    ("bank statement", "account statement"),
    (
        "investment portfolio",
        "portfolio statement",
        "holdings report",
        "asset allocation",
    ),
    ("contract", "agreement"),
    ("address", "residence", "domicile"),
    ("kyc", "know your customer", "customer due diligence"),
    ("risk profile", "risk questionnaire", "suitability assessment"),
)


@dataclass(frozen=True)
class Expansion:
    phrase: str
    terms: tuple[str, ...]


class Thesaurus:
    def __init__(self, concepts: Iterable[Iterable[str]] = CONCEPTS):
        self._concepts: list[list[Expansion]] = [
            [Expansion(phrase=p, terms=tuple(terms(p))) for p in concept]
            for concept in concepts
        ]

    def expand(self, query_terms: Iterable[str]) -> list[Expansion]:
        """
        Returns the phrases related to the query, excluding phrases the query
        already fully contains. A concept is triggered when every term of one of
        its phrases appears in the query.
        """
        # Example: "address proof" -> query {"address", "proof"}.
        # - "proof of address" is in the query (all its terms are), so its
        #   concept triggers and contributes "utility bill", "bank statement",
        #   ... but not "proof of address" itself, already searched as keywords.
        # - "address" alone triggers ("address", "residence", "domicile"),
        #   adding "residence" and "domicile". ("proof of residence", from the
        #   first concept, is a different phrase: `seen` only drops a phrase
        #   with exactly the same terms, e.g. "bank statement", which is in two
        #   concepts.)
        # Matching is by sets of terms: order and adjacency in the query don't
        # matter. In documents, expansions are matched as exact phrases (SQL).
        query = set(query_terms)
        # Term tuples already added: a phrase can belong to several concepts.
        seen: set[tuple[str, ...]] = set()
        expansions: list[Expansion] = []
        for concept in self._concepts:
            # Trigger: if query fully contain ANY phrase of this concept
            # (`<=` on sets is "is a subset of"). The `p.terms and` guard
            # matters: an empty set is a subset of anything, so a phrase of
            # only stopwords would otherwise trigger for every query.
            if not any(p.terms and set(p.terms) <= query for p in concept):
                continue
            for phrase in concept:
                # Skip phrases the query already contains: they're matched as
                # keywords, and counting them again as synonyms would score the
                # user's own words twice.
                if not phrase.terms or set(phrase.terms) <= query:
                    continue
                if phrase.terms in seen:
                    continue
                seen.add(phrase.terms)
                expansions.append(phrase)
        return expansions
