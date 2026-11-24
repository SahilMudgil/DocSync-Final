"""
Hybrid retrieval with Reciprocal Rank Fusion (RRF).
Input: a ChangedSymbol, all DocChunks, a BM25 retriever, a vector store and an optional code-search provider.
Output: top-K chunks ranked by score(d) = sum over retrievers of 1 / (rrf_k + rank_i(d)), plus a small bonus when
the chunk names the symbol exactly. Each hit keeps its rank in every retriever so reports can explain the choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from docsync.models import ChangedSymbol, DocChunk
from docsync.retrieval.code_search import CodeSearchProvider
from docsync.retrieval.lexical import BM25Retriever

EXACT_MENTION_BONUS = 0.01  # less than one rank step at k=60, so it breaks ties without overriding evidence


@dataclass
class RankedChunk:
    chunk: DocChunk
    score: float
    ranks: dict[str, int] = field(default_factory=dict)


def build_query(cs: ChangedSymbol) -> str:
    """Symbol name, signature, changed parameter names and the OLD values (stale docs still contain them)."""
    sym = cs.symbol
    short = sym.name.split(".")[-1]
    parts = [sym.name, short, sym.signature]
    if sym.docstring:
        parts.append(sym.docstring.strip().splitlines()[0])
    old = cs.old_symbol
    if old:
        new_params = {p.name: p for p in sym.params}
        for p in old.params:
            q = new_params.get(p.name)
            if q is None or q.default != p.default:
                parts.extend([p.name, p.default or ""])
        parts.extend(set(old.raises) ^ set(sym.raises))
    return " ".join(x for x in parts if x)


def fuse(ranked_lists: dict[str, list[DocChunk]], rrf_k: int = 60) -> dict[str, RankedChunk]:
    """RRF over named ranked lists (pure function, unit-tested with hand-computed scores)."""
    fused: dict[str, RankedChunk] = {}
    for name, chunks in ranked_lists.items():
        for rank, chunk in enumerate(chunks, start=1):
            entry = fused.setdefault(chunk.id, RankedChunk(chunk=chunk, score=0.0))
            if name not in entry.ranks:
                entry.ranks[name] = rank
                entry.score += 1.0 / (rrf_k + rank)
    return fused


def hybrid_rank(
    symbol: ChangedSymbol,
    chunks: list[DocChunk],
    lexical: BM25Retriever,
    embeddings,
    code_search: CodeSearchProvider | None = None,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[RankedChunk]:
    if not chunks:
        return []
    query = build_query(symbol)
    depth = max(top_k * 3, 10)
    lists: dict[str, list[DocChunk]] = {
        "bm25": [c for c, _ in lexical.search(query, top_k=depth)],
        getattr(embeddings, "backend", "vector"): [c for c, _ in embeddings.search(query, top_k=depth)],
    }
    if code_search is not None:
        short = symbol.symbol.name.split(".")[-1]
        by_file: dict[str, list[DocChunk]] = {}
        for c in chunks:
            by_file.setdefault(c.file, []).append(c)
        mapped: list[DocChunk] = []
        for hit in code_search.search(f"{short}(", limit=10):
            for c in by_file.get(hit.file, []):
                if c.start_line <= hit.line <= c.end_line and c not in mapped:
                    mapped.append(c)
        lists["code_search"] = mapped

    fused = fuse(lists, rrf_k)
    short = symbol.symbol.name.split(".")[-1]
    for entry in fused.values():
        if short in entry.chunk.mentioned_symbols or symbol.symbol.name in entry.chunk.mentioned_symbols:
            entry.score += EXACT_MENTION_BONUS
    return sorted(fused.values(), key=lambda e: e.score, reverse=True)[:top_k]


def hybrid_search(
    symbol: ChangedSymbol,
    chunks: list[DocChunk],
    lexical: BM25Retriever,
    embeddings,
    code_search: CodeSearchProvider | None = None,
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[DocChunk]:
    """Top-K chunks only (compatibility wrapper around hybrid_rank)."""
    return [e.chunk for e in hybrid_rank(symbol, chunks, lexical, embeddings, code_search, top_k, rrf_k)]
