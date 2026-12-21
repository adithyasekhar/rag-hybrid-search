from types import SimpleNamespace

import numpy as np
import pytest

from rag.chunking import Chunk, load_pages, page_text
from rag.contextualize import (ClaudeContextualizer, ContextCache, FakeContextualizer, Usage, contextualize_chunks,
                               price_of)
from rag.embeddings import HashEmbedder
from rag.evaluation import retrieval_metrics
from rag.index import build_index, load_index
from rag.rerank import OverlapReranker

PAGES = {
    "travel/receipts.md": "---\ntitle: Travel receipts\n---\n# Receipts\n\n" + "Keep every receipt you get. " * 10 +
                          "\n\n## Deadline\n\n" + "Submit them within five days after you return. " * 6,
    "security/laptops.md": "---\ntitle: Lost equipment\n---\n# Laptops\n\n" +
                           "Report a lost or stolen laptop to the IT service desk right away. " * 6,
}


def write_pages(root):
    for rel, raw in PAGES.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw, encoding="utf-8")


def test_embed_text_puts_context_between_heading_and_text():
    c = Chunk(id="a#0", doc="a.md", title="Travel", section="Receipts", text="Within five days.")
    assert c.embed_text == "Travel > Receipts\n\nWithin five days."
    c.context = "Deadline for travel receipts."
    assert c.embed_text == "Travel > Receipts\n\nDeadline for travel receipts.\n\nWithin five days."
    # Old chunks.jsonl rows (no "context" key) still load.
    assert Chunk(**{"id": "x", "doc": "d", "title": "t", "section": "", "text": "y"}).context == ""


def test_page_text_is_clean_and_titled():
    t = page_text(PAGES["travel/receipts.md"], "travel/receipts.md")
    assert t.startswith("# Travel receipts") and "---" not in t


class StubMessages:
    """Records messages.create calls and answers like the Messages API (usage with cache fields)."""

    def __init__(self, text="This chunk is from the Travel receipts page.", stop_reason="end_turn"):
        self.calls, self.text, self.stop_reason = [], text, stop_reason

    def create(self, **kw):
        self.calls.append(kw)
        first = len(self.calls) == 1
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.text)],
            usage=SimpleNamespace(input_tokens=40, output_tokens=30,
                                  cache_creation_input_tokens=1000 if first else 0,
                                  cache_read_input_tokens=0 if first else 1000))


def test_claude_contextualizer_caches_the_page_and_prices_usage():
    stub = StubMessages()
    ctx = ClaudeContextualizer("anthropic.claude-opus-5-5", client=SimpleNamespace(messages=stub))
    text, u1 = ctx.context("# Page\n\nwhole page", "a chunk")
    _, u2 = ctx.context("# Page\n\nwhole page", "another chunk")
    assert text == "This chunk is from the Travel receipts page."
    req = stub.calls[0]
    doc_block, instruction = req["messages"][0]["content"]
    assert doc_block["cache_control"] == {"type": "ephemeral"} and "whole page" in doc_block["text"]
    assert "a chunk" in instruction["text"] and "cache_control" not in instruction
    assert req["model"] == "anthropic.claude-opus-5-5" and req["output_config"] == {"effort": "low"}
    assert "temperature" not in req and "thinking" not in req
    assert u1.cache_write_tokens == 1000 and u2.cache_read_tokens == 1000
    # Opus 5.5: $4 in, $20 out, $5 cache write, $0.20 cache read (per million)
    assert u1.cost_usd == pytest.approx((40 * 4 + 30 * 20 + 1000 * 5) / 1e6)
    assert u2.cost_usd == pytest.approx((40 * 4 + 30 * 20 + 1000 * 0.2) / 1e6)


def test_model_id_picks_bedrock_or_the_claude_api(monkeypatch):
    import anthropic

    made = []
    monkeypatch.setattr(anthropic, "AnthropicBedrockMantle", lambda **kw: made.append(("bedrock", kw)) or "b")
    monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: made.append(("claude-api", kw)) or "a")
    bedrock = ClaudeContextualizer("anthropic.claude-opus-5-5", region="us-east-2")
    first_party = ClaudeContextualizer("claude-opus-5-5")
    assert (bedrock.provider, first_party.provider) == ("bedrock", "claude-api")
    assert made[0] == ("bedrock", {"aws_region": "us-east-2", "max_retries": 6})
    assert made[1] == ("claude-api", {"max_retries": 6})
    # Same price table for both: the Claude API ID has no prefix to strip.
    assert price_of("claude-opus-5-5", Usage(output_tokens=10**6)) == price_of("anthropic.claude-opus-5-5",
                                                                              Usage(output_tokens=10**6)) == 20.0


def test_refusal_gives_empty_context():
    ctx = ClaudeContextualizer(client=SimpleNamespace(messages=StubMessages(stop_reason="refusal")))
    text, u = ctx.context("doc", "chunk")
    assert text == "" and u.refusals == 1


def test_unknown_model_costs_nothing_rather_than_guessing():
    assert price_of("anthropic.some-future-model", Usage(input_tokens=10**6)) == 0.0


def test_contextualize_chunks_uses_disk_cache_and_survives_failures(tmp_path):
    pages = {"a.md": "# A page\n\nbody", "b.md": "# B page\n\nbody"}
    chunks = [Chunk(id=f"{d}#{i}", doc=d, title=d, section="", text=f"text {d} {i}")
              for d in pages for i in range(3)]
    cache = ContextCache(tmp_path / "ctx.sqlite")
    fake = FakeContextualizer()
    r1 = contextualize_chunks(chunks, pages, fake, cache, workers=2)
    assert fake.calls == 6 and r1.from_cache == 0
    assert {c.context for c in chunks} == {"From the A page page.", "From the B page page."}

    for c in chunks:
        c.context = ""
    r2 = contextualize_chunks(chunks, pages, fake, cache, workers=2)
    assert fake.calls == 6 and r2.from_cache == 6 and all(c.context for c in chunks)

    class Flaky(FakeContextualizer):
        name = "flaky"

        def context(self, document, chunk):
            if chunk.endswith("1"):
                raise RuntimeError("throttled")
            return super().context(document, chunk)

    for c in chunks:
        c.context = ""
    r3 = contextualize_chunks(chunks, pages, Flaky(), cache)
    assert r3.failed == 2 and sum(bool(c.context) for c in chunks) == 4
    # Failures are not cached, so the next build retries them.
    assert cache.get("flaky", pages["a.md"], "text a.md 1") is None


def test_contextual_index_keeps_chunk_ids_and_feeds_context_to_bm25(tmp_path):
    write_pages(tmp_path / "pages")
    emb = HashEmbedder()
    plain = build_index(tmp_path / "pages", tmp_path / "plain", emb)
    ctx = build_index(tmp_path / "pages", tmp_path / "ctx", emb, contextualizer=FakeContextualizer(),
                      context_cache=ContextCache(tmp_path / "c.sqlite"))
    assert plain["contextual_retrieval"] is None and ctx["contextual_retrieval"]["chunks"] == ctx["chunks"]

    a = load_index(tmp_path / "plain", emb, OverlapReranker())
    b = load_index(tmp_path / "ctx", emb, OverlapReranker())
    assert [c.id for c in a.chunks] == [c.id for c in b.chunks]
    assert all(c.context.startswith("From the ") for c in b.chunks)
    # The context reaches both BM25 and the embedded text; the plain index has none.
    assert all(c.context in t for c, t in zip(b.chunks, b.retriever.texts))
    assert not any("From the " in t for t in a.retriever.texts)
    laptop = next(c for c in b.chunks if c.doc == "security/laptops.md")
    q = [{"question": "stolen laptop service desk", "source_chunk": laptop.id, "source_doc": laptop.doc}]
    m = retrieval_metrics(b, q, "bm25")
    assert m["hit@1"] == 1.0 and m["failure@20"] == 0.0 and m["ranks"] == [1]
    assert set(load_pages(tmp_path / "pages")) == set(PAGES)
    a.close(), b.close()


def test_bedrock_reranker_maps_scores_back_to_passages():
    from rag.rerank import BedrockReranker, make_reranker

    class Stub:
        meta = SimpleNamespace(region_name="us-east-2")

        def __init__(self):
            self.calls = []

        def rerank(self, **kw):
            self.calls.append(kw)
            n = len(kw["sources"])
            return {"results": [{"index": i, "relevanceScore": (i + 1) / n} for i in reversed(range(n))]}

    stub = Stub()
    r = BedrockReranker("cohere.rerank-v3-5:0", client=stub)
    s = r.score("q", ["a", "b", "c", "d"])
    assert np.allclose(s, [0.25, 0.5, 0.75, 1.0])
    cfg = stub.calls[0]["rerankingConfiguration"]["bedrockRerankingConfiguration"]
    assert cfg["modelConfiguration"]["modelArn"] == "arn:aws:bedrock:us-east-2::foundation-model/cohere.rerank-v3-5:0"
    assert make_reranker("none") is None


def test_bedrock_embedder_normalizes_and_counts_tokens():
    import io
    import json

    from rag.embeddings import BedrockEmbedder

    class Stub:
        def invoke_model(self, **kw):
            body = json.loads(kw["body"])
            assert body["dimensions"] == 4 and body["normalize"] is True
            return {"body": io.BytesIO(json.dumps({"embedding": [3, 4, 0, 0], "inputTextTokenCount": 7}).encode())}

    e = BedrockEmbedder(dim=4, client=Stub())
    v = e.embed_documents(["x", "y"])
    assert v.shape == (2, 4) and np.allclose(v[0], [0.6, 0.8, 0, 0]) and e.tokens == 14
    assert e.name == "bedrock/amazon.titan-embed-text-v2:0"
