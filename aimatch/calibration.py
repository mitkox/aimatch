from __future__ import annotations

import math

from .models import ReasonedMatch


class DirectConfidenceCalibrator:
    def calibrate(self, matches: list[ReasonedMatch]) -> dict[str, float]:
        return {m.query_id: m.confidence if m.candidate_id else 0.0 for m in matches}


class SwissTournamentCalibrator:
    """
    Swiss-style pairwise ranking over query-candidate matches.
    This mirrors the paper's idea: use pairwise judgments to improve score ordering.
    """

    def __init__(self, rounds: int = 15, k_factor: float = 24.0) -> None:
        self.rounds = rounds
        self.k_factor = k_factor

    def calibrate(self, matches: list[ReasonedMatch]) -> dict[str, float]:
        active = [m for m in matches if m.candidate_id]
        ratings = {m.query_id: 1500.0 for m in active}

        if len(active) < 2:
            return {m.query_id: (m.confidence if m.candidate_id else 0.0) for m in matches}

        for _ in range(self.rounds):
            ordered = sorted(active, key=lambda m: ratings[m.query_id], reverse=True)
            for i in range(0, len(ordered) - 1, 2):
                left = ordered[i]
                right = ordered[i + 1]
                winner = self._judge(left, right)
                loser = right if winner.query_id == left.query_id else left
                self._elo_update(ratings, winner.query_id, loser.query_id)

        scores: dict[str, float] = {}
        for match in matches:
            if not match.candidate_id:
                scores[match.query_id] = 0.0
                continue
            rating = ratings[match.query_id]
            rating_score = 1.0 / (1.0 + math.exp(-(rating - 1500.0) / 400.0))
            scores[match.query_id] = 0.5 * match.confidence + 0.5 * rating_score
        return scores

    def _judge(self, left: ReasonedMatch, right: ReasonedMatch) -> ReasonedMatch:
        if left.confidence > right.confidence:
            return left
        if right.confidence > left.confidence:
            return right
        if left.query_id <= right.query_id:
            return left
        return right

    def _elo_update(self, ratings: dict[str, float], winner_id: str, loser_id: str) -> None:
        ra = ratings[winner_id]
        rb = ratings[loser_id]
        ea = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
        eb = 1.0 - ea
        ratings[winner_id] = ra + self.k_factor * (1.0 - ea)
        ratings[loser_id] = rb + self.k_factor * (0.0 - eb)

