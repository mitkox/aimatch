from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class RawProfile:
    profile_id: str
    texts: list[str]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExtractedProfile:
    profile_id: str
    summary: str
    tags: tuple[str, ...]
    fingerprint: str


@dataclass(frozen=True)
class SearchHit:
    candidate_id: str
    score: float


@dataclass(frozen=True)
class ReasonedMatch:
    query_id: str
    candidate_id: str | None
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MatchPrediction:
    query_id: str
    candidate_id: str | None
    score: float
    abstained: bool
    debug: dict[str, Any] = field(default_factory=dict)

