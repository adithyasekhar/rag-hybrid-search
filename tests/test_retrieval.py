import math

import numpy as np
import pytest

from rag.bm25 import BM25
from rag.chunking import chunk_page, clean_markdown, sections, window
from rag.embeddings import DatabricksEmbedder, EmbeddingCache, HashEmbedder
from rag.fusion import rrf
from rag.index import build_index, load_index
from rag.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from rag.rerank import OverlapReranker
from rag.text import tokenize


def test_tokenize_lowercases_stems_and_drops_stopwords():
    assert tokenize("The Running dogs, AND the cats!") == ["run", "dog", "cat"]


def test_bm25_matches_hand_computed_score():
    docs = ["apple banana", "apple apple cherry", "banana cherry durian"]
    bm = BM25(docs, k1=1.2, b=0.75)
    # "appl" appears in docs 0,1: idf = ln(1 + (3-2+0.5)/(2+0.5))
    idf = math.log(1 + 1.5 / 2.5)
    avgdl = (2 + 3 + 3) / 3
    expected = idf * 2 * 2.2 / (2 + 1.2 * (1 - 0.75 + 0.75 * 3 / avgdl))
    assert bm.scores("apple")[1] == pytest.approx(expected, rel=1e-5)
    assert [i for i, _ in bm.search("apple")] == [1, 0]  # higher tf wins
    assert bm.search("zebra") == []


def test_rrf_rewards_agreement_and_reports_ranks():
    fused = rrf({"bm25": [1, 2, 3], "dense": [2, 4, 1]}, k=60)
    assert [d for d, _, _ in fused][:2] == [2, 1]
    assert fused[0][2] == {"bm25": 2, "dense": 1}
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 61)


def test_metrics():
    q = {"a": 1, "b": 1}
    assert ndcg_at_k(["a", "b", "c"], q) == pytest.approx(1.0)
    assert ndcg_at_k(["c", "a"], q) == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert recall_at_k(["a", "c"], q, 2) == 0.5
    assert mrr_at_k(["c", "b"], q) == 0.5
    assert ndcg_at_k(["x"], {}) == 0.0


PAGE = """---
title: Travel guide
---
Intro sentence that is long enough to stand on its own as a chunk of handbook text for readers here.

## Booking
Book with the {% page "/tools/travel/" %} system. Ask in {% slack_channel "travel" "Travel help" %}.
{% comment %}internal note{% endcomment %}<b>Bold</b> and [a link](https://x.org).

```
# not a heading
```

### Rental cars
Short.

### Taxis
Taxis are allowed when no public transport is available within a reasonable walking distance of the venue.
"""


def test_clean_markdown_handles_templates_links_and_html():
    out = clean_markdown("See {% page \"/a/\" %}, ask {% slack_channel \"help\" %} {% comment %}x{% endcomment %}"
                         "<i>hi</i> [docs](http://d) {{ site.x }}")
    assert out == "See /a/, ask #help hi docs"


def test_sections_follow_heading_levels_and_ignore_code_fences():
    heads = [h for h, _ in sections(PAGE.split("---\n", 2)[2])]
    assert heads == [[], ["Booking"], ["Booking", "Rental cars"], ["Booking", "Taxis"]]


def test_chunk_page_merges_tiny_sections_and_keeps_context():
    chunks = chunk_page(PAGE, "travel.md", url="u", min_words=8)
    assert chunks[0].title == "Travel guide"
    booking = next(c for c in chunks if c.section == "Booking")
    assert "#travel" in booking.text and "internal note" not in booking.text and "<b>" not in booking.text
    merged = next(c for c in chunks if "Short." in c.text)  # "Short." was merged forward into Taxis
    assert "Taxis are allowed" in merged.text
    assert merged.embed_text.startswith("Travel guide > Booking > Rental cars")
    assert [c.id for c in chunks] == [f"travel.md#{i}" for i in range(len(chunks))]


def test_window_respects_size_and_overlaps():
    paras = [" ".join(f"w{p}_{i}" for i in range(40)) for p in range(10)]  # 10 paragraphs x 40 words
    out = window("\n\n".join(paras), max_words=100, overlap_words=40)
    assert all(len(c.split()) <= 100 for c in out)
    assert out[1].split()[0] == out[0].split("\n\n")[-1].split()[0]  # last paragraph carried over
    joined = " ".join(out)
    assert all(p.split()[0] in joined for p in paras)


def test_embedding_cache_avoids_repeat_calls(tmp_path):
    emb = HashEmbedder(cache=EmbeddingCache(tmp_path / "c.sqlite"))
    a = emb.embed_documents(["alpha beta", "gamma"])
    b = HashEmbedder(cache=EmbeddingCache(tmp_path / "c.sqlite"))
    b._embed_batch = lambda texts: (_ for _ in ()).throw(AssertionError("should be cached"))
    assert np.allclose(b.embed_documents(["alpha beta", "gamma"]), a)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)


def test_databricks_batches_respect_token_budget_and_size_cap():
    e = DatabricksEmbedder.__new__(DatabricksEmbedder)
    e.max_tokens_per_request, e.max_chars, e.max_texts = 1000, 2000, 10
    batches = e._batches(["x" * 2000] * 5 + ["y"] * 400)
    assert all(sum(min(len(t), 2000) // 4 + 8 for t in b) <= 1000 or len(b) == 1 for b in batches)
    assert all(len(b) <= 10 for b in batches)
    assert sum(len(b) for b in batches) == 405


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid_rerank"])
def test_retriever_modes_find_the_right_chunk(index, mode):
    res = index.retriever.search("lost laptop", k=3, mode=mode)
    assert index.chunks[res.hits[0].idx].doc == "security.md"
    assert len(res.hits) <= 3


def test_hybrid_reports_ranks_and_rerank_scores(index):
    res = index.retriever.search("submit taxi receipts", k=2, mode="hybrid_rerank")
    top = res.hits[0]
    assert index.chunks[top.idx].section == "Receipts"
    assert set(top.ranks) <= {"bm25", "dense"} and top.rerank_score is not None
    assert "rerank" in res.timings_ms
    with pytest.raises(ValueError):
        index.retriever.search("x", mode="nope")


def test_build_and_load_index_roundtrip(tmp_path):
    pages = tmp_path / "pages"
    (pages / "sub").mkdir(parents=True)
    (pages / "sub" / "travel.md").write_text(PAGE, encoding="utf-8")
    m = build_index(pages, tmp_path / "idx", HashEmbedder(), url_template="https://x/{path}")
    assert m["documents"] == 1 and m["chunks"] >= 2 and m["embedder"] == "hash-256"
    idx = load_index(tmp_path / "idx", HashEmbedder(), OverlapReranker())
    try:
        assert idx.chunks[0].url == "https://x/sub/travel.md"
        hit = idx.retriever.search("taxis public transport", k=1).hits[0]
        assert "Taxis" in idx.chunks[hit.idx].text
    finally:
        idx.close()
    with pytest.raises(ValueError):
        load_index(tmp_path / "idx", HashEmbedder(dim=64), None)


def test_evaluation_stops_on_an_outage_but_the_api_falls_back(index):
    """A benchmark run on half a search engine would publish wrong numbers, so falling back has to be asked for."""
    class Down:
        name = "down"

        def embed_query(self, text):
            raise RuntimeError("embedding service down")

        def score(self, query, passages):
            raise RuntimeError("reranker down")

    r = index.retriever
    r.embedder = Down()
    with pytest.raises(RuntimeError, match="embedding service down"):
        r.search("lost laptop", mode="hybrid")
    r.fall_back = True
    res = r.search("lost laptop", k=2, mode="hybrid_rerank")
    assert res.degraded == ["dense"] and res.hits[0].rerank_score is not None
    r.reranker = Down()
    res = r.search("lost laptop", k=2, mode="hybrid_rerank")
    assert res.degraded == ["dense", "rerank"] and index.chunks[res.hits[0].idx].section == "Laptops"
