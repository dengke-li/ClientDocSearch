from src.services.search.synonyms import Thesaurus
from src.services.search.text import terms


def phrases(thesaurus: Thesaurus, query: str) -> set[str]:
    return {e.phrase for e in thesaurus.expand(terms(query))}


def test_word_order_and_stopwords_do_not_matter():
    thesaurus = Thesaurus()
    assert phrases(thesaurus, "address proof") == phrases(
        thesaurus, "proof of the address"
    )


def test_address_proof_expands_to_utility_bill():
    expanded = phrases(Thesaurus(), "address proof")
    assert {"utility bill", "bank statement", "residence"} <= expanded
    # Phrases already contained in the query are not re-added.
    assert "proof of address" not in expanded


def test_plural_query_still_triggers_concept():
    assert "utility bill" in phrases(Thesaurus(), "proofs of addresses")


def test_unrelated_query_does_not_expand():
    assert phrases(Thesaurus(), "quarterly fund performance") == set()


def test_expansion_is_deduplicated_across_concepts():
    # "bank statement" belongs to two triggered concepts.
    thesaurus = Thesaurus([("a b", "bank statement"), ("a", "bank statement")])
    expanded = [e.phrase for e in thesaurus.expand(terms("a b"))]
    assert expanded.count("bank statement") == 1


def test_partial_phrase_does_not_trigger():
    # "utility" alone is not "utility bill".
    assert phrases(Thesaurus(), "utility") == set()
