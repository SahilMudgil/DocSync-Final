"""
LangChain + ChromaDB RAG pipeline for repository Q&A (CSE 4011 CO3 alignment).
Input: DocChunks, a question, and an LLM provider (gemini | ollama | fake).
Output: Same citation-grounded dict contract as RepositoryQABot, powered by ChromaDB + LangChain LCEL.
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

from docsync.llm.base import LLMError
from docsync.llm.factory import get_chat_model
from docsync.llm.prompts import CODE_QA_V1_SYSTEM, CODE_QA_V1_USER
from docsync.models import DocChunk
from docsync.retrieval.embeddings import TfidfVectorStore, _encode, dense_available
from docsync.retrieval.hybrid import fuse
from docsync.retrieval.lexical import BM25Retriever, tokenize


def _require_langchain_chroma() -> tuple[Any, Any, Any, Any, Any]:
    """Import LangChain Core and ChromaDB lazily so slim CI installs remain functional."""
    try:
        import chromadb
        from langchain_core.documents import Document
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.retrievers import BaseRetriever
        from langchain_core.runnables import RunnableLambda
    except ImportError as exc:
        raise ImportError(
            "LangChain + ChromaDB dependencies are not installed. "
            "Install them with: pip install -e .[rag] (or pip install langchain-core chromadb)."
        ) from exc
    return chromadb, Document, ChatPromptTemplate, BaseRetriever, RunnableLambda


class ChromaVectorStore:
    """ChromaDB-backed vector store implementing DocSync's .search(query, top_k) protocol."""

    def __init__(
        self,
        chunks: list[DocChunk],
        backend: str = "auto",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        chromadb, _, _, _, _ = _require_langchain_chroma()
        self.chunks = chunks
        self.model_name = model_name
        eff = (os.getenv("DOCSYNC_EMBEDDING_BACKEND") or backend or "auto").strip().lower()
        self._use_dense = eff in ("dense", "auto") and dense_available()
        self.backend = "chroma-dense" if self._use_dense else "chroma-tfidf"
        self._tfidf: TfidfVectorStore | None = None
        self._vocab: list[str] = []
        self._vocab_index: dict[str, int] = {}
        self._chunk_by_id = {c.id: c for c in chunks}
        self._collection = None

        if not chunks:
            return

        client = chromadb.EphemeralClient()
        self._collection = client.create_collection(
            name=f"docsync_{uuid.uuid4().hex[:12]}",
            metadata={"hnsw:space": "cosine"},
        )
        if not self._use_dense:
            self._tfidf = TfidfVectorStore(chunks)
            self._vocab = sorted(self._tfidf.idf.keys())[:2048]
            self._vocab_index = {term: idx for idx, term in enumerate(self._vocab)}

        embeddings = self._embed_texts([c.text for c in chunks])
        valid = [
            (c, vec) for c, vec in zip(chunks, embeddings) if any(abs(v) > 0.0 for v in vec)
        ]
        if not valid:
            self._collection = None
            return

        self._collection.add(
            ids=[c.id for c, _ in valid],
            documents=[c.text for c, _ in valid],
            embeddings=[vec for _, vec in valid],
            metadatas=[
                {"file": c.file, "start_line": c.start_line, "end_line": c.end_line}
                for c, _ in valid
            ],
        )

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        if self._use_dense:
            try:
                return _encode(self.model_name, texts).tolist()
            except Exception:
                # Fall back to TF-IDF vectors if offline/model load fails in auto mode.
                self._use_dense = False
                self.backend = "chroma-tfidf"
                self._tfidf = TfidfVectorStore(self.chunks)
                self._vocab = sorted(self._tfidf.idf.keys())[:2048]
                self._vocab_index = {term: idx for idx, term in enumerate(self._vocab)}

        assert self._tfidf is not None
        dim = max(1, len(self._vocab))
        vectors: list[list[float]] = []
        from collections import Counter

        for text in texts:
            weights = self._tfidf._weigh(Counter(tokenize(text)))
            vec = [0.0] * dim
            for term, weight in weights.items():
                idx = self._vocab_index.get(term)
                if idx is not None:
                    vec[idx] = float(weight)
            vectors.append(vec)
        return vectors

    def search(self, query: str, top_k: int = 5) -> list[tuple[DocChunk, float]]:
        if self._collection is None or not query.strip():
            return []
        q_vec = self._embed_texts([query])[0]
        if not any(abs(v) > 0.0 for v in q_vec):
            return []
        n_results = min(top_k, self._collection.count())
        if n_results <= 0:
            return []
        res = self._collection.query(query_embeddings=[q_vec], n_results=n_results)
        ids = (res.get("ids") or [[]])[0]
        distances = (res.get("distances") or [[]])[0]
        hits: list[tuple[DocChunk, float]] = []
        for cid, dist in zip(ids, distances):
            chunk = self._chunk_by_id.get(cid)
            sim = 1.0 - float(dist)
            if chunk is not None and sim > 0.0:
                hits.append((chunk, sim))
        return hits


class LangChainQABot:
    """Repository Q&A bot orchestrated with LangChain LCEL and backed by ChromaDB + BM25 RRF."""

    rag_engine = "langchain"

    def __init__(
        self,
        chunks: list[DocChunk],
        provider: str = "gemini",
        model: str | None = None,
        cfg: dict | None = None,
        vectors: Any = None,
    ) -> None:
        _, Document, ChatPromptTemplate, BaseRetriever, RunnableLambda = _require_langchain_chroma()
        self.chunks = chunks
        self.lexical = BM25Retriever(chunks)
        retrieval_cfg = (cfg or {}).get("retrieval", {}) if cfg else {}
        backend = retrieval_cfg.get("embedding_backend", "auto")
        emb_model = retrieval_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        self.vectors = (
            vectors
            if vectors is not None and isinstance(vectors, ChromaVectorStore)
            else ChromaVectorStore(chunks, backend=backend, model_name=emb_model)
        )
        self.llm = get_chat_model(provider=provider, model=model, cfg=cfg)
        self._top_k = 4

        lexical_ref = self.lexical
        vectors_ref = self.vectors
        bot_ref = self

        class _HybridChromaRetriever(BaseRetriever):
            def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Any]:
                k = bot_ref._top_k
                lists = {
                    "bm25": [c for c, _ in lexical_ref.search(query, top_k=k * 3)],
                    "chroma": [c for c, _ in vectors_ref.search(query, top_k=k * 3)],
                }
                fused = sorted(fuse(lists).values(), key=lambda e: e.score, reverse=True)
                return [
                    Document(
                        page_content=entry.chunk.text,
                        metadata={
                            "id": entry.chunk.id,
                            "file": entry.chunk.file,
                            "start_line": entry.chunk.start_line,
                            "end_line": entry.chunk.end_line,
                        },
                    )
                    for entry in fused[:k]
                ]

        self.retriever = _HybridChromaRetriever()
        self._prompt = ChatPromptTemplate.from_messages(
            [("system", CODE_QA_V1_SYSTEM), ("human", CODE_QA_V1_USER)]
        )

        def _prepare(inputs: dict[str, Any]) -> dict[str, Any]:
            docs = self.retriever.invoke(inputs["query"])
            context = "\n\n".join(
                f"[{d.metadata['id']}] ({d.metadata['file']}:{d.metadata['start_line']}-{d.metadata['end_line']})\n"
                f"<<<\n{d.page_content[:1500]}\n>>>"
                for d in docs
            )
            return {"query": inputs["query"], "context": context, "docs": docs}

        def _invoke_model(state: dict[str, Any]) -> dict[str, Any]:
            docs = state["docs"]
            citations = [
                {
                    "id": d.metadata["id"],
                    "file": d.metadata["file"],
                    "lines": f"{d.metadata['start_line']}-{d.metadata['end_line']}",
                }
                for d in docs
            ]
            if not docs:
                return {
                    "query": state["query"],
                    "answer": "I cannot find this in the indexed repository.",
                    "citations": [],
                    "context_chunks_count": 0,
                    "model": self.llm.label,
                    "tokens": 0,
                    "latency_s": 0.0,
                    "rag_engine": self.rag_engine,
                }
            prompt_value = self._prompt.invoke({"query": state["query"], "context": state["context"]})
            messages = prompt_value.to_messages()
            sys_txt = str(messages[0].content)
            usr_txt = str(messages[1].content)
            start = time.perf_counter()
            try:
                resp = self.llm.generate(sys_txt, usr_txt)
                answer, tokens = resp.text, resp.input_tokens + resp.output_tokens
                label = f"{self.llm.provider}:{resp.model}"
            except LLMError as exc:
                answer, tokens, label = f"The model could not answer: {exc}", 0, f"{self.llm.label} (failed)"
            return {
                "query": state["query"],
                "answer": answer.strip(),
                "citations": citations,
                "context_chunks_count": len(docs),
                "model": label,
                "tokens": tokens,
                "latency_s": round(time.perf_counter() - start, 2),
                "rag_engine": self.rag_engine,
            }

        self._chain = RunnableLambda(_prepare) | RunnableLambda(_invoke_model)

    def retrieve(self, query: str, top_k: int = 4) -> list[DocChunk]:
        self._top_k = top_k
        docs = self.retriever.invoke(query)
        by_id = {c.id: c for c in self.chunks}
        return [by_id[d.metadata["id"]] for d in docs if d.metadata["id"] in by_id]

    def answer_query(self, query: str, top_k: int = 4) -> dict[str, Any]:
        self._top_k = top_k
        return self._chain.invoke({"query": query})
