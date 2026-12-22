"""Retrieval metrics for the handbook question set (one known source chunk per question)."""
from __future__ import annotations


def retrieval_metrics(index, questions: list[dict], mode: str, depth: int = 20) -> dict:
    """Where does each question's source chunk rank? hit@k, MRR@10, and Anthropic's Contextual Retrieval metric,
    failure@20 = share of questions whose source chunk is not in the top 20."""
    ids = [c.id for c in index.chunks]
    ranks, page_hits = [], []
    # All at once through the paced, patient path: embedding one query at a time is for users, and gives up quickly.
    vecs = [None] * len(questions) if mode.startswith("bm25") else \
        index.retriever.embedder.embed_queries([q["question"] for q in questions])
    for q, vec in zip(questions, vecs):
        hits = index.retriever.search(q["question"], k=depth, mode=mode, query_vector=vec).hits
        got = [ids[h.idx] for h in hits]
        ranks.append(got.index(q["source_chunk"]) + 1 if q["source_chunk"] in got else None)
        page_hits.append(any(index.chunks[h.idx].doc == q["source_doc"] for h in hits[:5]))
    n = len(questions)

    def hit(k: int) -> float:
        return round(sum(r is not None and r <= k for r in ranks) / n, 3)

    return {"hit@1": hit(1), "hit@5": hit(5), "hit@10": hit(10), "hit@20": hit(20),
            "failure@20": round(1 - hit(20), 3),
            "mrr@10": round(sum(1 / r for r in ranks if r and r <= 10) / n, 3),
            "source_page_in_top5": round(sum(page_hits) / n, 3),
            "ranks": ranks}
