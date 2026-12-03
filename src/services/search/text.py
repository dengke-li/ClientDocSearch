"""
Text normalisation helpers for search: tokens, terms and normalized strings.

Everything here is deliberately dependency-free and deterministic: tokens are
lower-cased ASCII-ish alphanumerics, camelCase is split ("NevisWealth" ->
"nevis wealth"), and a light plural stemmer folds "bills" onto "bill".
"""

import re
import unicodedata

# The empty position between two letters where a new camelCase word starts.
# Lookarounds only, so it matches no characters: substituting " " inserts a
# space. Two cases:
# - lower/digit then upper:            "Nevis|Wealth", "Q1|Report"
# - an acronym's last capital, before
#   a capitalised word:                "KYC|Report" (not "K|Y|C")
_CAMEL_BOUNDARY = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
# Runs of ASCII letters and digits. Applied after accent folding and
# lower-casing, so everything else (spaces, punctuation, "@") separates tokens:
# "john.doe@neviswealth.com" -> john, doe, neviswealth, com.
_TOKEN = re.compile(r"[a-z0-9]+")
_NON_ALNUM = re.compile(r"[^a-z0-9]")


STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers herself him
    himself his how i if in into is it its itself just me more most my myself no
    nor not now of off on once only or other our ours ourselves out over own same
    she should so some such than that the their theirs them themselves then there
    these they this those through to too under until up very was we were what when
    where which while who whom why will with you your yours yourself yourselves
    """.split()
)


def fold(text: str) -> str:
    """Strips accents so that "Zürich" and "Zurich" compare equal."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def split_camel_case(text: str) -> str:
    """Inserts spaces at camel case boundaries, e.g., "NevisWealth" -> "Nevis Wealth"."""
    return _CAMEL_BOUNDARY.sub(" ", text)


def normalize(text: str) -> str:
    """Lower-cases and drops every non-alphanumeric character."""
    return _NON_ALNUM.sub("", fold(text).lower())


def tokenize(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """
    Words of `text`, lower-cased and accent-free, camelCase split:
    "NevisWealth Zürich" -> ["nevis", "wealth", "zurich"]. The camelCase split
    must happen before lower-casing, which erases the capitals it relies on.
    """
    tokens = _TOKEN.findall(fold(split_camel_case(text)).lower())
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def stem(token: str) -> str:
    """
    A minimal plural stemmer. Aggressive stemmers (Porter, ...) conflate too much
    for short domain vocabularies, so only plural forms are folded.
    """
    # Short words ("gas", "tax", "bus") and numbers are left alone: they are
    # rarely plurals, and stripping an "s" would mangle them.
    if len(token) <= 3 or token.isdigit():
        return token
    # The rules are checked from most to least specific; the first one wins.
    # "policies" -> "policy". Not 4-letter words such as "ties" or "lies".
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    # "addresses" -> "address" (drop "es", keep the double "s").
    if token.endswith("sses"):
        return token[:-2]
    # "branches" -> "branch", "taxes" -> "tax": "es" after a hissing sound.
    if token.endswith(("ches", "shes", "xes", "zes")):
        return token[:-2]
    # "bills" -> "bill", but not singulars that end in "s":
    # "address" (ss), "status" (us), "analysis" (is).
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def terms(text: str) -> list[str]:
    """Tokenizes, drops stopwords and stems - the unit of document indexing."""
    return [stem(t) for t in tokenize(text)]
