"""The real service with one change: a word-overlap reranker, so the live tests need no 90 MB model download."""
import rag.rerank


def create_app():
    rag.rerank.make_reranker = lambda spec: rag.rerank.OverlapReranker()
    from rag.api import create_app

    return create_app()
