from __future__ import annotations

from .models import ExtractedProfile, ReasonedMatch, SearchHit
from .text import normalize_tokens, tokenize


def _fingerprint_terms(text: str) -> set[str]:
    return set(normalize_tokens(tokenize(text)))


class HeuristicReasoner:
    """
    Reasoning stage over shortlist candidates.
    Approximates the paper's LLM-based candidate comparison with deterministic scoring.
    """

    def __init__(self, abstain_threshold: float = 0.55) -> None:
        self.abstain_threshold = abstain_threshold

    def choose(
        self,
        query: ExtractedProfile,
        hits: list[SearchHit],
        candidate_index: dict[str, ExtractedProfile],
    ) -> ReasonedMatch:
        if not hits:
            return ReasonedMatch(query_id=query.profile_id, candidate_id=None, confidence=0.0)

        scored: list[tuple[SearchHit, float, float]] = []
        qterms = _fingerprint_terms(query.fingerprint)
        for hit in hits:
            candidate = candidate_index[hit.candidate_id]
            cterms = _fingerprint_terms(candidate.fingerprint)
            overlap = self._tag_similarity(qterms, cterms)
            search_component = max(0.0, min(1.0, hit.score))
            combined = 0.45 * search_component + 0.55 * overlap
            scored.append((hit, combined, overlap))

        scored.sort(key=lambda x: x[1], reverse=True)
        best_hit, best_combined, best_overlap = scored[0]
        second_combined = scored[1][1] if len(scored) > 1 else 0.0
        margin = max(0.0, best_combined - second_combined)

        confidence = max(
            0.0,
            min(1.0, best_combined + 0.30 * margin + 0.25 * max(0.0, best_hit.score)),
        )
        if confidence < self.abstain_threshold:
            return ReasonedMatch(
                query_id=query.profile_id,
                candidate_id=None,
                confidence=confidence,
                evidence={
                    "best_candidate": best_hit.candidate_id,
                    "best_overlap": best_overlap,
                    "combined_score": best_combined,
                    "margin": margin,
                },
            )

        shared_tags = sorted(
            qterms.intersection(_fingerprint_terms(candidate_index[best_hit.candidate_id].fingerprint))
        )
        return ReasonedMatch(
            query_id=query.profile_id,
            candidate_id=best_hit.candidate_id,
            confidence=confidence,
            evidence={
                "best_overlap": best_overlap,
                "combined_score": best_combined,
                "margin": margin,
                "shared_tags": shared_tags[:8],
            },
        )

    @staticmethod
    def _tag_similarity(a: set[str], b: set[str]) -> float:
        if not a and not b:
            return 0.0
        inter = len(a.intersection(b))
        union = len(a.union(b))
        containment = inter / max(1, len(a))
        jaccard = inter / max(1, union)
        return 0.6 * jaccard + 0.4 * containment
