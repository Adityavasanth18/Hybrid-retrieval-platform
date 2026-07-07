from app.services.chunking import chunk_text, split_sentences


def test_short_text_single_chunk():
    chunks = chunk_text("Hello world. This is short.", chunk_size_words=100, overlap_words=10)
    assert len(chunks) == 1
    assert chunks[0].position == 0
    assert chunks[0].num_words == 5


def test_long_text_multiple_chunks_with_overlap():
    text = ". ".join(f"Sentence number {i} has exactly six words here" for i in range(100)) + "."
    chunks = chunk_text(text, chunk_size_words=50, overlap_words=10)
    assert len(chunks) > 1
    # every chunk respects the size budget
    assert all(c.num_words <= 50 for c in chunks)
    # consecutive chunks share overlapping words
    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()
    assert first_words[-10:] == second_words[:10]
    # positions are sequential
    assert [c.position for c in chunks] == list(range(len(chunks)))


def test_giant_sentence_hard_split():
    text = " ".join(["word"] * 500)  # one "sentence", no punctuation
    chunks = chunk_text(text, chunk_size_words=100, overlap_words=20)
    assert all(c.num_words <= 100 for c in chunks)
    total = sum(c.num_words for c in chunks)
    assert total >= 500  # overlap may duplicate words but nothing is lost


def test_overlap_must_be_smaller_than_chunk():
    import pytest

    with pytest.raises(ValueError):
        chunk_text("some text", chunk_size_words=10, overlap_words=10)


def test_sentence_splitting():
    sents = split_sentences("First one. Second one! Third? 4th begins with a digit.")
    assert len(sents) == 4
