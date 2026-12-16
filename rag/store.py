"""Vector store on Qdrant: embedded on-disk mode for local runs (`path=`), or a Qdrant server (`url=`)."""
from __future__ import annotations

import numpy as np
from qdrant_client import QdrantClient, models


class VectorStore:
    def __init__(self, collection: str, dim: int, path: str | None = None, url: str | None = None):
        if url:
            self.client = QdrantClient(url=url)
        elif path:
            self.client = QdrantClient(path=path)
        else:
            self.client = QdrantClient(location=":memory:")
        self.collection, self.dim = collection, dim

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count if self.exists() else 0

    def recreate(self) -> None:
        if self.exists():
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection, vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE))

    def upsert(self, vectors: np.ndarray, payloads: list[dict], start_id: int = 0, batch: int = 256) -> None:
        for i in range(0, len(vectors), batch):
            self.client.upsert(self.collection, points=[
                models.PointStruct(id=start_id + i + j, vector=v.tolist(), payload=p)
                for j, (v, p) in enumerate(zip(vectors[i:i + batch], payloads[i:i + batch]))])

    def search(self, vector: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k, with_payload=False)
        return [(int(p.id), float(p.score)) for p in res.points]

    def close(self) -> None:
        self.client.close()
