"""
Vector retrieval over documentation chunks, with two honest backends.
Input: DocChunks, a backend choice ("auto" | "dense" | "tfidf") and the embedding model name.
Output: a store with .search(query, top_k) -> [(chunk, score)] and .backend naming what actually ran.
dense = sentence-transformers (default all-MiniLM-L6-v2, 384-d, normalised) + FAISS IndexFlatIP (exact cosine);
tfidf = pure-Python TF-IDF cosine, used when the optional [ml] extra is not installed (CI, slim Docker image).
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from collections import Counter, OrderedDict

from docsync.models import DocChunk
from docsync.retrieval.lexical import tokenize

log = logging.getLogger(__name__)


class TfidfVectorStore:
    """Sparse TF-IDF vectors with cosine similarity. No external dependencies."""

    backend = "tfidf"

    def __init__(self, chunks: list[DocChunk]) -> None:
        self.chunks = chunks
        docs = [Counter(tokenize(c.text)) for c in chunks]
        n = max(1, len(docs))
        df = Counter(t for d in docs for t in d)
        self.idf = {t: math.log((1 + n) / (1 + f)) + 1.0 for t, f in df.items()}
        self.doc_vectors = [self._weigh(d) for d in docs]

    def _weigh(self, counts: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, query: str, top_k: int = 5) -> list[tuple[DocChunk, float]]:
        q = self._weigh(Counter(tokenize(query)))
        if not q or not self.chunks:
            return []
        scored = []
        for chunk, vec in zip(self.chunks, self.doc_vectors):
            sim = sum(w * vec.get(t, 0.0) for t, w in q.items())
            if sim > 0:
                scored.append((chunk, sim))
        scored.sort(key=lambda p: p[1], reverse=True)
        return scored[:top_k]


# Kept so older imports (`SimpleVectorStore`) keep working; it is the TF-IDF backend.
SimpleVectorStore = TfidfVectorStore

_MODELS: dict[str, object] = {}
_MODEL_LOCK = threading.Lock()
_EMBED_CACHE: OrderedDict[str, object] = OrderedDict()
_CACHE_MAX = 20000


def _prepare_hf_env(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
    """huggingface_hub reads these at import time, so set them before the first import."""
    import os

    if _model_cached(model_name):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def dense_available() -> bool:
    _prepare_hf_env()
    try:
        import faiss  # noqa: F401
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def _model_cached(model_name: str) -> bool:
    import os
    from pathlib import Path

    hub = Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return (hub / f"models--{model_name.replace('/', '--')}").is_dir()


def load_embedding_model(model_name: str):
    """Load once per process; later calls are instant (keeps the dashboard and demo fast)."""
    with _MODEL_LOCK:
        if model_name not in _MODELS:
            _prepare_hf_env(model_name)  # once downloaded: no Hub round-trip, no progress noise
            from sentence_transformers import SentenceTransformer

            _MODELS[model_name] = SentenceTransformer(model_name, device="cpu")
        return _MODELS[model_name]


def _encode(model_name: str, texts: list[str]):
    """Encode texts with an in-memory cache keyed by (model, text hash)."""
    import numpy as np

    keys = [hashlib.sha1(f"{model_name}\0{t}".encode()).hexdigest() for t in texts]
    missing = [(k, t) for k, t in zip(keys, texts) if k not in _EMBED_CACHE]
    if missing:
        model = load_embedding_model(model_name)
        vecs = model.encode([t for _, t in missing], normalize_embeddings=True, batch_size=64,
                            show_progress_bar=False, convert_to_numpy=True)
        for (k, _), v in zip(missing, vecs):
            _EMBED_CACHE[k] = v.astype("float32")
            if len(_EMBED_CACHE) > _CACHE_MAX:
                _EMBED_CACHE.popitem(last=False)
    return np.vstack([_EMBED_CACHE[k] for k in keys]).astype("float32")


class DenseVectorStore:
    """Sentence-transformer embeddings in a FAISS inner-product index (cosine on normalised vectors)."""

    backend = "dense"

    def __init__(self, chunks: list[DocChunk], model_name: str) -> None:
        import faiss

        self.chunks = chunks
        self.model_name = model_name
        self.index = None
        if chunks:
            vectors = _encode(model_name, [c.text for c in chunks])
            self.index = faiss.IndexFlatIP(vectors.shape[1])
            self.index.add(vectors)

    def search(self, query: str, top_k: int = 5) -> list[tuple[DocChunk, float]]:
        if self.index is None or not query.strip():
            return []
        q = _encode(self.model_name, [query])
        scores, ids = self.index.search(q, min(top_k, len(self.chunks)))
        return [(self.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0 and s > 0]


def build_vector_store(chunks: list[DocChunk], backend: str = "auto",
                       model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    """Create the requested store. `auto` uses dense when installed and loadable, else TF-IDF."""
    if backend == "tfidf":
        return TfidfVectorStore(chunks)
    if backend in ("dense", "auto") and dense_available():
        try:
            return DenseVectorStore(chunks, model_name)
        except Exception as exc:  # model download/offline failure: fall back, and the store name says so
            if backend == "dense":
                raise
            log.warning("Dense embeddings unavailable (%s); using TF-IDF", exc)
    elif backend == "dense":
        raise RuntimeError("Dense backend requested but sentence-transformers/faiss are not installed "
                           "(pip install -e .[ml])")
    return TfidfVectorStore(chunks)


def describe_backend(store) -> str:
    if getattr(store, "backend", "") == "dense":
        return f"dense ({store.model_name.split('/')[-1]} + FAISS)"
    return "tfidf"
