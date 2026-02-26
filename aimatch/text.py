from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[a-z0-9]+")

DEFAULT_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "my",
    "no",
    "not",
    "of",
    "on",
    "or",
    "s",
    "so",
    "that",
    "the",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "to",
    "up",
    "was",
    "we",
    "were",
    "will",
    "with",
    "you",
    "your",
}


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def normalize_tokens(tokens: list[str], stopwords: set[str] | None = None) -> list[str]:
    stops = stopwords if stopwords is not None else DEFAULT_STOPWORDS
    return [t for t in tokens if len(t) > 2 and t not in stops and not t.isdigit()]


def join_texts(texts: list[str]) -> str:
    return "\n".join(t.strip() for t in texts if t and t.strip())

