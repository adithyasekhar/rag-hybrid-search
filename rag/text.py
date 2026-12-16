"""Tokenizer for BM25: lowercase, split on non-alphanumerics, drop English stopwords, Snowball-stem."""
from __future__ import annotations

import re
from functools import lru_cache

import snowballstemmer

# Lucene's English stopword list (the one Elasticsearch's `english` analyzer uses).
STOPWORDS = frozenset(
    "a an and are as at be but by for if in into is it no not of on or such that the their then there these they "
    "this to was will with".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")
_stemmer = snowballstemmer.stemmer("english")


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    return _stemmer.stemWord(word)


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
