from __future__ import annotations

import math
from collections import Counter
from typing import Callable

from .models import ExtractedProfile, RawProfile
from .text import join_texts, normalize_tokens, tokenize


class HeuristicExtractor:
    """
    Lightweight extraction stage for AIMatch-style ESRC.
    It creates compact profile tags from noisy, unstructured posts.
    """

    def __init__(self, max_tags: int = 12) -> None:
        self.max_tags = max_tags
        self._doc_freq: Counter[str] = Counter()
        self._num_docs = 0

    def fit(self, profiles: list[RawProfile]) -> None:
        self._doc_freq.clear()
        self._num_docs = len(profiles)
        for profile in profiles:
            text = join_texts(profile.texts)
            uniq = set(normalize_tokens(tokenize(text)))
            self._doc_freq.update(uniq)

    def batch_extract(
        self,
        profiles: list[RawProfile],
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, ExtractedProfile]:
        total = len(profiles)
        out: dict[str, ExtractedProfile] = {}
        for idx, profile in enumerate(profiles, 1):
            out[profile.profile_id] = self.extract(profile)
            if progress_callback is not None:
                progress_callback(idx, total)
        return out

    def extract(self, profile: RawProfile) -> ExtractedProfile:
        text = join_texts(profile.texts)
        tokens = normalize_tokens(tokenize(text))
        counts = Counter(tokens)

        if not counts:
            return ExtractedProfile(
                profile_id=profile.profile_id,
                summary="",
                tags=(),
                fingerprint="",
            )

        scores: list[tuple[str, float]] = []
        for token, tf in counts.items():
            idf = self._idf(token)
            scores.append((token, tf * idf))
        scores.sort(key=lambda x: (-x[1], x[0]))
        ranked_terms = [token for token, _ in scores]
        tags = tuple(ranked_terms[: self.max_tags])

        summary = ", ".join(tags[:8])
        keep = max(32, self.max_tags * 4)
        fingerprint = " ".join(ranked_terms[:keep])
        return ExtractedProfile(
            profile_id=profile.profile_id,
            summary=summary,
            tags=tags,
            fingerprint=fingerprint,
        )

    def _idf(self, token: str) -> float:
        if self._num_docs == 0:
            return 1.0
        df = self._doc_freq.get(token, 0)
        return math.log((self._num_docs + 1) / (df + 1)) + 1.0
