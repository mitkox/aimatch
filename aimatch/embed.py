from __future__ import annotations

import math
from collections import Counter

from .text import normalize_tokens, tokenize

SparseVector = dict[str, float]


class SparseTfidfEmbedder:
    """Sparse TF-IDF embeddings to keep the implementation dependency-free."""

    def __init__(self) -> None:
        self._idf: dict[str, float] = {}
        self._fitted = False

    def fit(self, docs: dict[str, str]) -> None:
        doc_freq: Counter[str] = Counter()
        n_docs = len(docs)
        for text in docs.values():
            terms = set(normalize_tokens(tokenize(text)))
            doc_freq.update(terms)

        self._idf = {
            term: math.log((n_docs + 1) / (df + 1)) + 1.0 for term, df in doc_freq.items()
        }
        self._fitted = True

    def fit_transform(self, docs: dict[str, str]) -> dict[str, SparseVector]:
        self.fit(docs)
        return {doc_id: self.transform(text) for doc_id, text in docs.items()}

    def transform(self, text: str) -> SparseVector:
        if not self._fitted:
            raise RuntimeError("SparseTfidfEmbedder must be fitted before transform().")

        tokens = normalize_tokens(tokenize(text))
        tf = Counter(tokens)
        if not tf:
            return {}

        weights: SparseVector = {}
        for term, count in tf.items():
            idf = self._idf.get(term, 0.0)
            if idf > 0.0:
                weights[term] = count * idf

        norm = math.sqrt(sum(v * v for v in weights.values()))
        if norm == 0.0:
            return {}
        return {k: v / norm for k, v in weights.items()}

