import json
import re

import httpx
import pytest

from rag.bm25 import BM25
from rag.chunking import Chunk
from rag.embeddings import HashEmbedder
from rag.index import Index
from rag.llm import GatewayClient
from rag.rerank import OverlapReranker
from rag.retriever import HybridRetriever
from rag.store import VectorStore

DOCS = [
    ("travel.md", "Travel", "Booking", "Book flights through the travel system at least 14 days before departure."),
    ("travel.md", "Travel", "Receipts", "Submit hotel and taxi receipts within five days after the trip ends."),
    ("leave.md", "Leave", "Annual leave", "Request annual leave in the time system and tell your supervisor first."),
    ("security.md", "Security", "Laptops", "Report a lost or stolen laptop to the IT service desk immediately."),
    ("tools.md", "Tools", "Slack", "Use the #help channel in Slack to ask questions about tools and access."),
]


def make_index() -> Index:
    chunks = [Chunk(id=f"{d}#{i}", doc=d, title=t, section=s, text=x, url=f"https://example.org/{d}")
              for i, (d, t, s, x) in enumerate(DOCS)]
    texts = [c.embed_text for c in chunks]
    emb = HashEmbedder()
    store = VectorStore("test", emb.dim)
    store.recreate()
    store.upsert(emb.embed_documents(texts), [{"chunk_id": c.id} for c in chunks])
    r = HybridRetriever(texts, BM25(texts), store, emb, OverlapReranker(), candidates=5)
    return Index(chunks=chunks, retriever=r, store=store,
                 manifest={"chunks": len(chunks), "documents": 4, "embedder": emb.name})


@pytest.fixture
def index():
    idx = make_index()
    yield idx
    idx.close()


class FakeGateway:
    """Stands in for the LLM gateway. `answer` is the generator's reply; `verdicts` the verifier's."""

    def __init__(self, answer="", verdicts="[]", fail=False):
        self.answer, self.verdicts, self.fail, self.calls = answer, verdicts, fail, []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append(body)
        if self.fail:
            return httpx.Response(502, json={"error": {"code": "upstream_unavailable", "message": "all down"}})
        system = body["messages"][0]["content"]
        text = self.verdicts if "check whether claims" in system else self.answer
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "x_gateway": {"served_by": f"fake/{body['model']}", "cost_usd": 0.0001, "fell_back": False}})

    def client(self) -> GatewayClient:
        return GatewayClient(url="http://gw", api_key="k", transport=httpx.MockTransport(self.handler))

    @property
    def routes(self):
        return [c["model"] for c in self.calls]
