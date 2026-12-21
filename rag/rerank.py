"""Cross-encoder reranking: reads (query, passage) together, so it can judge relevance far better than comparing
two independently computed vectors. Default model: cross-encoder/ms-marco-MiniLM-L6-v2 (22M params, Apache-2.0)."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> np.ndarray: ...


class CrossEncoderReranker:
    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L6-v2", batch_size: int = 32, max_length: int = 512,
                 threads: int | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if threads:
            torch.set_num_threads(threads)
        self._torch = torch
        self.name = model.rstrip("/").split("/")[-1]
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).eval()
        self.batch_size, self.max_length = batch_size, max_length

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        out = []
        with self._torch.inference_mode():
            for i in range(0, len(passages), self.batch_size):
                part = passages[i:i + self.batch_size]
                enc = self.tok([query] * len(part), part, padding=True, truncation="only_second",
                               max_length=self.max_length, return_tensors="pt")
                out.append(self.model(**enc).logits[:, 0].float().numpy())
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


class OverlapReranker:
    """Test double: fraction of query terms found in the passage."""
    name = "overlap"

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        from .text import tokenize

        q = set(tokenize(query))
        return np.array([len(q & set(tokenize(p))) / max(len(q), 1) for p in passages], dtype=np.float32)


class BedrockReranker:
    """Amazon Bedrock Rerank (e.g. cohere.rerank-v3-5:0 or amazon.rerank-v1:0) through bedrock-agent-runtime.
    Scores are relevance probabilities in [0, 1], not cross-encoder logits, so a relevance threshold tuned for the
    MiniLM cross-encoder (RAG_MIN_RERANK_SCORE=-4) does not carry over: set one for this scale."""

    def __init__(self, model_id: str = "cohere.rerank-v3-5:0", region: str | None = None, client=None):
        if client is None:
            import boto3

            client = boto3.client("bedrock-agent-runtime", region_name=region)
        self.client = client
        region = region or client.meta.region_name
        self.model_arn = f"arn:aws:bedrock:{region}::foundation-model/{model_id}"
        self.name = f"bedrock/{model_id}"

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        out = np.zeros(len(passages), dtype=np.float32)
        for start in range(0, len(passages), 100):  # well under the API's per-request document limit
            part = passages[start:start + 100]
            res = self.client.rerank(
                queries=[{"type": "TEXT", "textQuery": {"text": query}}],
                sources=[{"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": p}}}
                         for p in part],
                rerankingConfiguration={"type": "BEDROCK_RERANKING_MODEL", "bedrockRerankingConfiguration": {
                    "numberOfResults": len(part), "modelConfiguration": {"modelArn": self.model_arn}}})
            for r in res["results"]:
                out[start + r["index"]] = r["relevanceScore"]
        return out


def make_reranker(spec: str | None, **kw) -> Reranker | None:
    """'bedrock:<model id>' | a Hugging Face id or local path | 'none'."""
    if not spec or spec == "none":
        return None
    if spec.startswith("bedrock:"):
        return BedrockReranker(spec.split(":", 1)[1], **kw)
    return CrossEncoderReranker(spec)
