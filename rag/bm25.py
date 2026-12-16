"""BM25 (Okapi) over an inverted index. Scoring touches only the postings of the query's terms."""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .text import tokenize


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):  # Lucene / Elasticsearch defaults
        self.k1, self.b = k1, b
        self.n = len(texts)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(self.n, dtype=np.float32)
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                postings[term].append((i, tf))
        self.avgdl = float(lengths.mean()) if self.n else 0.0
        self._norm = k1 * (1 - b + b * lengths / max(self.avgdl, 1e-9))
        self.postings = {t: (np.array([d for d, _ in p], dtype=np.int32), np.array([f for _, f in p], dtype=np.float32))
                         for t, p in postings.items()}

    def idf(self, term: str) -> float:
        df = len(self.postings[term][0]) if term in self.postings else 0
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))  # Lucene's always-positive BM25 IDF

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float32)
        for term, qtf in Counter(tokenize(query)).items():
            if term not in self.postings:
                continue
            docs, tf = self.postings[term]
            out[docs] += qtf * self.idf(term) * tf * (self.k1 + 1) / (tf + self._norm[docs])
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        nonzero = np.flatnonzero(s)
        if len(nonzero) == 0:
            return []
        top = nonzero[np.argsort(-s[nonzero], kind="stable")[:k]]
        return [(int(i), float(s[i])) for i in top]
