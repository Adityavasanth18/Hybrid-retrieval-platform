"""Sentence-aware sliding-window chunking.

Strategy: split into sentences, greedily pack sentences into windows of
~`chunk_size_words`, then carry the last `overlap_words` words into the
next chunk. Sentence-aware packing avoids chopping ideas mid-sentence
(better retrieval precision); overlap preserves cross-boundary context
(better recall).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


@dataclass(frozen=True)
class TextChunk:
    position: int
    text: str
    num_words: int


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE_SPLIT.split(text)]
    return [p for p in parts if p]


def chunk_text(
    text: str,
    chunk_size_words: int = 220,
    overlap_words: int = 40,
) -> list[TextChunk]:
    if overlap_words >= chunk_size_words:
        raise ValueError("overlap_words must be smaller than chunk_size_words")

    # Paragraphs first: hard boundaries we never merge across sloppily.
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        sentences.extend(split_sentences(para.replace("\n", " ")))

    chunks: list[TextChunk] = []
    current: list[str] = []   # words in the window under construction
    position = 0

    def flush() -> None:
        nonlocal current, position
        if not current:
            return
        chunk_words = current
        chunks.append(
            TextChunk(position=position, text=" ".join(chunk_words), num_words=len(chunk_words))
        )
        position += 1
        # seed next window with the overlap tail
        current = chunk_words[-overlap_words:] if overlap_words else []

    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
        # Sentence-aware: if it won't fit in the remaining space but WOULD
        # fit in a fresh window, start a new window rather than splitting it.
        fits_fresh = len(words) <= chunk_size_words - overlap_words
        if current and fits_fresh and len(current) + len(words) > chunk_size_words:
            flush()
        # Pack (hard-splitting only sentences longer than a full window).
        i = 0
        while i < len(words):
            space = chunk_size_words - len(current)
            take = words[i : i + space]
            current.extend(take)
            i += len(take)
            if len(current) >= chunk_size_words:
                flush()

    # Flush the remainder unless it is nothing but the carried overlap tail.
    if current and (len(current) > overlap_words or not chunks):
        chunks.append(
            TextChunk(position=position, text=" ".join(current), num_words=len(current))
        )

    return chunks
