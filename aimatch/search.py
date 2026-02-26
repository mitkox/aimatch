from __future__ import annotations

import heapq

from .embed import SparseVector
from .models import SearchHit


def cosine_sparse(a: SparseVector, b: SparseVector) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(term, 0.0) for term, value in a.items())


def top_k_candidates(
    query_vec: SparseVector,
    candidate_vectors: dict[str, SparseVector],
    k: int,
) -> list[SearchHit]:
    scored = [
        SearchHit(candidate_id=candidate_id, score=cosine_sparse(query_vec, vector))
        for candidate_id, vector in candidate_vectors.items()
    ]
    return heapq.nlargest(k, scored, key=lambda x: x.score)

