"""HTTP API.  uvicorn --factory rag.api:create_app --port 8000

Environment: RAG_INDEX_DIR (default index/), RAG_EMBEDDER (databricks:databricks-gte-large-en), DATABRICKS_CONFIG_PROFILE,
RAG_RERANKER (Hugging Face id or local path), QDRANT_URL (optional server), GATEWAY_URL, GATEWAY_API_KEY,
RAG_ANSWER_ROUTE (smart), RAG_VERIFY_ROUTE (open-weights), RAG_MIN_RERANK_SCORE.
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .answer import Answerer
from .retriever import MODES


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(5, ge=1, le=50)
    mode: str = "hybrid_rerank"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    k: int = Field(6, ge=1, le=20)


def _default_components():
    from .embeddings import EmbeddingCache, make_embedder
    from .index import load_index
    from .llm import GatewayClient
    from .rerank import CrossEncoderReranker

    index_dir = Path(os.environ.get("RAG_INDEX_DIR", "index"))
    profile = os.environ.get("DATABRICKS_CONFIG_PROFILE") or None
    spec = os.environ.get("RAG_EMBEDDER", "databricks:databricks-gte-large-en")
    kw = {"profile": profile} if spec.startswith("databricks") and profile else {}
    embedder = make_embedder(spec, cache=EmbeddingCache(index_dir / "query_cache.sqlite"), **kw)
    reranker = CrossEncoderReranker(os.environ.get("RAG_RERANKER", "cross-encoder/ms-marco-MiniLM-L6-v2"))
    index = load_index(index_dir, embedder, reranker, qdrant_url=os.environ.get("QDRANT_URL") or None)
    return index, GatewayClient()


def create_app(index=None, llm=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        idx, client = (index, llm) if index is not None else _default_components()
        app.state.index = idx
        app.state.answerer = Answerer(
            idx, client, answer_route=os.environ.get("RAG_ANSWER_ROUTE", "smart"),
            verify_route=os.environ.get("RAG_VERIFY_ROUTE", "open-weights"),
            min_rerank_score=float(os.environ.get("RAG_MIN_RERANK_SCORE", "-4.0")))
        yield
        if index is None:
            idx.close()

    app = FastAPI(title="Handbook RAG", version="1.0.0", lifespan=lifespan)

    @app.get("/healthz")
    def healthz():
        m = app.state.index.manifest
        return {"status": "ok", "chunks": m["chunks"], "documents": m["documents"], "embedder": m["embedder"]}

    @app.post("/search")
    def search(req: SearchRequest):
        if req.mode not in MODES:
            raise HTTPException(400, f"mode must be one of {list(MODES)}")
        idx = app.state.index
        res = idx.retriever.search(req.query, k=req.k, mode=req.mode)
        return {"query": req.query, "mode": req.mode, "timings_ms": res.timings_ms, "hits": [
            {"rank": r, "chunk_id": idx.chunks[h.idx].id, "title": idx.chunks[h.idx].title,
             "section": idx.chunks[h.idx].section, "url": idx.chunks[h.idx].url, "score": round(h.score, 4),
             "retriever_ranks": h.ranks, "text": idx.chunks[h.idx].text}
            for r, h in enumerate(res.hits, start=1)]}

    @app.post("/ask")
    def ask(req: AskRequest):
        return app.state.answerer.ask(req.question, k=req.k).to_dict()

    return app
