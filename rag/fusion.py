"""Reciprocal rank fusion (Cormack et al., 2009): score = sum over rankings of 1 / (k + rank)."""
from __future__ import annotations


def rrf(rankings: dict[str, list[int]], k: int = 60) -> list[tuple[int, float, dict[str, int]]]:
    """rankings: name -> doc ids, best first. Returns (doc, fused score, {name: 1-based rank}) best first."""
    scores: dict[int, float] = {}
    ranks: dict[int, dict[str, int]] = {}
    for name, ids in rankings.items():
        for rank, doc in enumerate(ids, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
            ranks.setdefault(doc, {})[name] = rank
    order = sorted(scores, key=lambda d: (-scores[d], min(ranks[d].values())))
    return [(d, scores[d], ranks[d]) for d in order]
