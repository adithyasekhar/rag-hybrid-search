from conftest import FakeGateway, make_index
from fastapi.testclient import TestClient

from rag.api import create_app


def test_api_search_and_ask():
    gw = FakeGateway(answer="Submit receipts within five days [1].", verdicts='[{"claim": 1, "supported": true}]')
    idx = make_index()
    with TestClient(create_app(index=idx, llm=gw.client(), auth="off")) as c:
        assert c.get("/healthz").json()["chunks"] == 5
        r = c.post("/search", json={"query": "taxi receipts", "k": 2, "mode": "hybrid"}).json()
        assert r["hits"][0]["section"] == "Receipts" and set(r["hits"][0]["retriever_ranks"]) == {"bm25", "dense"}
        assert c.post("/search", json={"query": "x", "mode": "bogus"}).status_code == 400
        assert c.post("/search", json={"query": ""}).status_code == 422
        a = c.post("/ask", json={"question": "When are taxi receipts due?"}).json()
        assert a["status"] == "answered" and a["sentences"][0]["status"] == "supported"
        assert a["sources"][0]["url"] == "https://example.org/travel.md"
    idx.close()
