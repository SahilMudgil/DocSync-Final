"""
Repository Q&A bot (retrieval-augmented generation with citations).
Input: DocChunks of a repository, a question, and a provider (gemini | ollama | fake).
Output: dict with answer, cited file:line ranges, model label, latency and token usage.
Retrieval fuses BM25 and the vector store with RRF; the model is told to answer only from the retrieved context.
"""

from __future__ import annotations

import time
from typing import Any

from docsync.llm.base import LLMError
from docsync.llm.factory import get_chat_model
from docsync.llm.prompts import CODE_QA_V1_SYSTEM, CODE_QA_V1_USER
from docsync.models import DocChunk
from docsync.retrieval.embeddings import build_vector_store
from docsync.retrieval.hybrid import fuse
from docsync.retrieval.lexical import BM25Retriever


def create_qa_bot(
    chunks: list[DocChunk],
    provider: str = "gemini",
    model: str | None = None,
    cfg: dict | None = None,
    vectors: Any = None,
    rag_engine: str = "custom",
):
    """Build either the custom hybrid RRF bot or the LangChain + ChromaDB bot."""
    if rag_engine == "langchain":
        from docsync.rag.langchain_bot import LangChainQABot

        return LangChainQABot(chunks, provider=provider, model=model, cfg=cfg, vectors=vectors)
    return RepositoryQABot(chunks, provider=provider, model=model, cfg=cfg, vectors=vectors)


class RepositoryQABot:
    rag_engine = "custom"

    def __init__(self, chunks: list[DocChunk], provider: str = "gemini", model: str | None = None,
                 cfg: dict | None = None, vectors: Any = None) -> None:
        self.chunks = chunks
        self.lexical = BM25Retriever(chunks)
        backend = (cfg or {}).get("retrieval", {}).get("embedding_backend", "tfidf") if cfg else "tfidf"
        self.vectors = vectors if vectors is not None else build_vector_store(chunks, backend)
        self.llm = get_chat_model(provider=provider, model=model, cfg=cfg)

    def retrieve(self, query: str, top_k: int = 4) -> list[DocChunk]:
        lists = {"bm25": [c for c, _ in self.lexical.search(query, top_k=top_k * 3)],
                 "vector": [c for c, _ in self.vectors.search(query, top_k=top_k * 3)]}
        fused = sorted(fuse(lists).values(), key=lambda e: e.score, reverse=True)
        return [e.chunk for e in fused[:top_k]]

    def answer_query(self, query: str, top_k: int = 4) -> dict[str, Any]:
        chunks = self.retrieve(query, top_k)
        citations = [{"id": c.id, "file": c.file, "lines": f"{c.start_line}-{c.end_line}"} for c in chunks]
        if not chunks:
            return {"query": query, "answer": "I cannot find this in the indexed repository.", "citations": [],
                    "context_chunks_count": 0, "model": self.llm.label, "latency_s": 0.0}
        context = "\n\n".join(f"[{c.id}] ({c.file}:{c.start_line}-{c.end_line})\n<<<\n{c.text[:1500]}\n>>>"
                              for c in chunks)
        start = time.perf_counter()
        try:
            resp = self.llm.generate(CODE_QA_V1_SYSTEM, CODE_QA_V1_USER.format(query=query, context=context))
            answer, tokens = resp.text, resp.input_tokens + resp.output_tokens
            label = f"{self.llm.provider}:{resp.model}"  # the model that answered (may be a 503 fallback)
        except LLMError as exc:
            answer, tokens, label = f"The model could not answer: {exc}", 0, f"{self.llm.label} (failed)"
        return {"query": query, "answer": answer.strip(), "citations": citations,
                "context_chunks_count": len(chunks), "model": label, "tokens": tokens,
                "latency_s": round(time.perf_counter() - start, 2)}
