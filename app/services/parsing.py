"""Multi-format document parsing → plain text.

Supported: PDF (pypdf), Markdown (structure stripped), plain text.
Parsing is deliberately isolated from chunking so new formats
(docx, html) can be added without touching the pipeline.
"""

from __future__ import annotations

import io
import re

import structlog

logger = structlog.get_logger(__name__)

_MD_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"```.*?```", re.DOTALL), " "),          # fenced code blocks
    (re.compile(r"`([^`]*)`"), r"\1"),                    # inline code
    (re.compile(r"!\[[^\]]*\]\([^)]*\)"), " "),           # images
    (re.compile(r"\[([^\]]*)\]\([^)]*\)"), r"\1"),        # links → text
    (re.compile(r"^#{1,6}\s*", re.MULTILINE), ""),        # headings
    (re.compile(r"[*_]{1,3}([^*_]+)[*_]{1,3}"), r"\1"),   # bold/italics
    (re.compile(r"^\s*[-+*]\s+", re.MULTILINE), ""),      # bullets
    (re.compile(r"^\s*\d+\.\s+", re.MULTILINE), ""),      # numbered lists
    (re.compile(r"^>+\s?", re.MULTILINE), ""),            # blockquotes
]


class UnsupportedFormatError(ValueError):
    pass


def parse_markdown(text: str) -> str:
    for pattern, repl in _MD_PATTERNS:
        text = pattern.sub(repl, text)
    return normalize_whitespace(text)


def parse_pdf(data: bytes) -> str:
    from pypdf import PdfReader  # imported lazily; optional in test envs

    reader = PdfReader(io.BytesIO(data))
    pages = [page.extract_text() or "" for page in reader.pages]
    return normalize_whitespace("\n".join(pages))


def normalize_whitespace(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse(filename: str, data: bytes, content_type: str | None = None) -> str:
    """Route bytes to the right parser based on extension / content type."""
    name = filename.lower()
    if name.endswith(".pdf") or content_type == "application/pdf":
        return parse_pdf(data)
    text = data.decode("utf-8", errors="replace")
    if name.endswith((".md", ".markdown")) or content_type == "text/markdown":
        return parse_markdown(text)
    if name.endswith((".txt", ".text", ".log", ".rst")) or (content_type or "").startswith("text/"):
        return normalize_whitespace(text)
    raise UnsupportedFormatError(f"Unsupported format: {filename} ({content_type})")
