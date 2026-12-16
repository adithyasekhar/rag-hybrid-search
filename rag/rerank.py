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
