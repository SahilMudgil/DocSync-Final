"""
Lexical (BM25) search over documentation chunks.
Input: DocChunks and a query string.
Output: (chunk, score) pairs ranked by BM25 (rank_bm25.BM25Okapi); chunks that share no term with the
query are dropped so they cannot pick up fused scores later. Identifiers are split on snake_case and camelCase.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from docsync.models import DocChunk

_CAMEL_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_2 = re.compile(r"([a-z0-9])([A-Z])")
_WORD = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word and identifier parts: `fetchData(timeout_s=30)` -> fetch, data, timeout, s, 30."""
    spaced = _CAMEL_2.sub(r"\1 \2", _CAMEL_1.sub(r"\1 \2", text))
    return [t for t in _WORD.findall(spaced.lower()) if len(t) > 1 or t.isdigit()]


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[DocChunk]) -> None:
        self.chunks = chunks
        corpus = [tokenize(c.text) for c in chunks]
        self._token_sets = [set(doc) for doc in corpus]
        self.bm25 = BM25Okapi(corpus) if any(corpus) else None

    def search(self, query: str, top_k: int = 5) -> list[tuple[DocChunk, float]]:
        if self.bm25 is None:
            return []
        q = tokenize(query)
        if not q:
            return []
        q_set = set(q)
        scores = self.bm25.get_scores(q)
        # BM25Okapi can score shared terms <= 0 in tiny corpora (IDF floor), so filter on term overlap instead
        pairs = [(c, float(s)) for c, s, toks in zip(self.chunks, scores, self._token_sets) if toks & q_set]
        pairs.sort(key=lambda p: p[1], reverse=True)
        return pairs[:top_k]
