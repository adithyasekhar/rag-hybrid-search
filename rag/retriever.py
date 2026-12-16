"""Hybrid retrieval: BM25 and dense search run independently, are merged with reciprocal rank fusion, and the
fused candidates are reordered by a cross-encoder."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .bm25 import BM25
from .embeddings import Embedder
from .fusion import rrf
from .rerank import Reranker
from .store import VectorStore

MODES = ("bm25", "dense", "hybrid", "bm25_rerank", "dense_rerank", "hybrid_rerank")


@dataclass
class Hit:
    idx: int
    score: float
    ranks: dict[str, int] = field(default_factory=dict)  # 1-based rank from each retriever that found it
    rerank_score: float | None = None


@dataclass
class SearchResult:
    hits: list[Hit]
    timings_ms: dict[str, float]


class HybridRetriever:
    def __init__(self, texts: list[str], bm25: BM25, store: VectorStore, embedder: Embedder,
                 reranker: Reranker | None = None, candidates: int = 50, rrf_k: int = 60):
        self.texts, self.bm25, self.store, self.embedder, self.reranker = texts, bm25, store, embedder, reranker
        self.candidates, self.rrf_k = candidates, rrf_k

    def search(self, query: str, k: int = 10, mode: str = "hybrid_rerank", candidates: int | None = None,
               query_vector: np.ndarray | None = None) -> SearchResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = max(candidates or self.candidates, k)
        t: dict[str, float] = {}
        lists: dict[str, list[int]] = {}
        if mode.startswith(("bm25", "hybrid")):
            t0 = time.perf_counter()
            lists["bm25"] = [i for i, _ in self.bm25.search(query, n)]
            t["bm25"] = (time.perf_counter() - t0) * 1000
        if mode.startswith(("dense", "hybrid")):
            t0 = time.perf_counter()
            qv = query_vector if query_vector is not None else self.embedder.embed_query(query)
            t["embed_query"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            lists["dense"] = [i for i, _ in self.store.search(qv, n)]
            t["vector_search"] = (time.perf_counter() - t0) * 1000
        fused = rrf(lists, self.rrf_k)[:n]
        hits = [Hit(idx=d, score=s, ranks=r) for d, s, r in fused]
        if mode.endswith("_rerank"):
            if self.reranker is None:
                raise ValueError("no reranker configured")
            t0 = time.perf_counter()
            scores = self.reranker.score(query, [self.texts[h.idx] for h in hits])
            for h, s in zip(hits, scores):
                h.rerank_score = h.score = float(s)
            hits.sort(key=lambda h: -h.score)
            t["rerank"] = (time.perf_counter() - t0) * 1000
        return SearchResult(hits=hits[:k], timings_ms={k_: round(v, 1) for k_, v in t.items()})
