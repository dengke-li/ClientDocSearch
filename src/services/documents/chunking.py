"""
Splits text into chunks, with the `semantic-text-splitter` library.

Embedding models have a limited context (512 tokens for BGE) and a single
vector for a long document blurs its topics together, so documents are
embedded chunk by chunk. The splitter cuts at the largest natural boundary
that fits: paragraphs, then sentences, then words, and only cuts inside a word
for text without any (a base64 blob). Consecutive chunks overlap, so a fact
stated across a boundary is still whole in one of them.
"""

from dataclasses import dataclass
from functools import lru_cache

from semantic_text_splitter import TextSplitter

# ~1000 characters is ~250 tokens of English: well inside a 512-token context.
MAX_CHUNK_CHARS = 1000
# Share of a chunk repeated at the start of the next one: 200 characters at the
# default size, room for one or two sentences.
CHUNK_OVERLAP_RATIO = 0.2


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str


@lru_cache
def _splitter(max_chars: int, overlap: int) -> TextSplitter:
    return TextSplitter(max_chars, overlap=overlap)


def split_text(text: str, max_chars: int, overlap: int = 0) -> list[str]:
    """
    Splits `text` into pieces of at most `max_chars`, at natural boundaries,
    each starting with up to `overlap` characters from the end of the previous
    piece. Leading and trailing whitespace is trimmed; blank text gives [].
    """
    return _splitter(max_chars, overlap).chunks(text)


def chunk_document(
    title: str, content: str, max_chars: int = MAX_CHUNK_CHARS
) -> list[Chunk]:
    """
    Splits a document into overlapping chunks of at most `max_chars` of body
    text. Each chunk's text is "title\\nbody"; the title is not counted in
    `max_chars`.
    """
    bodies = split_text(content, max_chars, int(max_chars * CHUNK_OVERLAP_RATIO))
    # Empty (or whitespace-only) content: still index the title, so the
    # document can be found by it.
    if not bodies:
        return [Chunk(index=0, text=title.strip())]
    # The title gives each chunk context: "Amount due CHF 84.20." means little
    # on its own, "Electricity invoice\nAmount due CHF 84.20." embeds as a bill.
    return [
        Chunk(index=i, text=f"{title.strip()}\n{body}") for i, body in enumerate(bodies)
    ]
