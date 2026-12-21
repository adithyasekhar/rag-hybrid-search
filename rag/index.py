"""Build and load a searchable index: chunks.jsonl + Qdrant vectors + manifest. BM25 is rebuilt at load (~1 s)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .bm25 import BM25
from .chunking import Chunk, chunk_directory, load_pages
from .embeddings import Embedder
from .rerank import Reranker
from .retriever import HybridRetriever
from .store import VectorStore

COLLECTION = "handbook"


@dataclass
class Index:
    chunks: list[Chunk]
    retriever: HybridRetriever
    store: VectorStore
    manifest: dict

    def close(self) -> None:
        self.store.close()


def build_index(corpus_dir: Path, index_dir: Path, embedder: Embedder, url_template: str = "",
                source: str = "", max_words: int = 300, overlap_words: int = 50, contextualizer=None,
                context_cache=None, context_workers: int = 8, progress=None) -> dict:
    """Chunk, optionally contextualize (Contextual Retrieval), embed and store. Chunking does not depend on the
    contextualizer, so a plain and a contextual index have identical chunk ids and can be compared directly."""
    index_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    chunks = chunk_directory(corpus_dir, url_template, max_words=max_words, overlap_words=overlap_words)
    context_report = None
    if contextualizer is not None:
        from .contextualize import contextualize_chunks

        context_report = contextualize_chunks(chunks, load_pages(corpus_dir), contextualizer, context_cache,
                                              workers=context_workers, progress=progress).to_dict()
    vecs = embedder.embed_documents([c.embed_text for c in chunks])
    store = VectorStore(COLLECTION, vecs.shape[1], path=str(index_dir / "qdrant"))
    store.recreate()
    store.upsert(vecs, [{"chunk_id": c.id, "doc": c.doc} for c in chunks])
    store.close()
    with open(index_dir / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    lengths = sorted(len(c.text.split()) for c in chunks)
    manifest = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": source,
                "documents": len({c.doc for c in chunks}), "chunks": len(chunks), "embedder": embedder.name,
                "dim": int(vecs.shape[1]), "chunking": {"max_words": max_words, "overlap_words": overlap_words},
                "chunk_words": {"median": lengths[len(lengths) // 2], "max": lengths[-1]},
                "contextual_retrieval": context_report,
                "build_seconds": round(time.perf_counter() - t0, 1)}
    (index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_index(index_dir: Path, embedder: Embedder, reranker: Reranker | None, qdrant_url: str | None = None,
               candidates: int = 30) -> Index:
    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["embedder"] != embedder.name:
        raise ValueError(f"index was built with {manifest['embedder']}, not {embedder.name}")
    chunks = [Chunk(**json.loads(l)) for l in open(index_dir / "chunks.jsonl", encoding="utf-8")]
    store = VectorStore(COLLECTION, manifest["dim"], url=qdrant_url,
                        path=None if qdrant_url else str(index_dir / "qdrant"))
    if store.count() != len(chunks):
        raise ValueError(f"vector store has {store.count()} points, chunks.jsonl has {len(chunks)}")
    texts = [c.embed_text for c in chunks]
    retriever = HybridRetriever(texts, BM25(texts), store, embedder, reranker, candidates=candidates)
    return Index(chunks=chunks, retriever=retriever, store=store, manifest=manifest)
