from src.services.documents.chunking import MAX_CHUNK_CHARS, chunk_document


def body(chunk_text: str) -> str:
    return chunk_text.split("\n", 1)[1]


def test_short_document_is_one_chunk_with_title():
    [chunk] = chunk_document("Utility bill", "Amount due CHF 84.20.")
    assert chunk.index == 0
    assert chunk.text == "Utility bill\nAmount due CHF 84.20."


def test_empty_content_still_yields_a_title_chunk():
    assert [c.text for c in chunk_document("Title", "   ")] == ["Title"]


def test_long_document_is_split_at_sentences_within_limit():
    sentences = [f"Sentence number {i} is here." for i in range(200)]
    chunks = chunk_document("T", " ".join(sentences), max_chars=200)
    assert len(chunks) > 1
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert len(body(chunk.text)) <= 200
        assert body(chunk.text).endswith(".")


def test_chunks_overlap_by_whole_sentences():
    sentences = [f"Sentence number {i} is here." for i in range(40)]
    first, second, *_ = chunk_document("T", " ".join(sentences), max_chars=200)
    # The second chunk starts with the first chunk's last sentence.
    last_sentence = body(first.text).rsplit(". ", 1)[-1]
    assert body(second.text).startswith(last_sentence)


def test_every_sentence_is_kept():
    sentences = [f"Fact {i}." for i in range(300)]
    chunks = chunk_document("T", " ".join(sentences), max_chars=120)
    text = " ".join(body(c.text) for c in chunks)
    assert all(s in text for s in sentences)


def test_oversized_sentence_and_word_are_split():
    content = "word " * 500 + "x" * 2500
    chunks = chunk_document("T", content)
    assert all(len(body(c.text)) <= MAX_CHUNK_CHARS for c in chunks)
    # Nothing is lost; overlapping chunks repeat some of the x's.
    assert "".join(body(c.text) for c in chunks).count("x") >= 2500
    assert body(chunks[-1].text).endswith("x")


def test_paragraphs_are_preferred_boundaries():
    paragraph = "A short sentence in this paragraph. " * 4
    content = f"{paragraph.strip()}\n\n{paragraph.strip()}"
    chunks = chunk_document("T", content, max_chars=len(paragraph) + 10)
    assert [body(c.text) for c in chunks] == [paragraph.strip()] * 2
