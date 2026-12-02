"""Ask the repo: retrieval-augmented Q&A over the indexed docs and docstrings, with citations."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.ui import state, theme
from docsync.config import model_for
from docsync.rag.qa_bot import create_qa_bot

EXAMPLES = ["How does the hybrid judge decide when the LLM disagrees with the rules?",
            "What does fast mode do differently from full mode?",
            "How is a fix patch applied safely?"]


@st.cache_resource(show_spinner=False, max_entries=8)
def _bot(repo: str, head: str | None, backend: str, provider: str, rag_engine: str):
    index = state.repo_index(repo, head, backend)
    cfg = state.config(provider)
    vectors = None if rag_engine == "langchain" else index.vectors
    return create_qa_bot(index.chunks, provider, cfg=cfg, vectors=vectors, rag_engine=rag_engine)


def _ask(repo: str, provider: str, rag_engine: str, question: str) -> None:
    # Dense vectors only once the background warm-up finished, so a question never waits for torch
    backend = "auto" if state.embedding_warmup()["state"] == "ready" else "tfidf"
    with st.spinner(f"Retrieving and asking {model_for(state.config(), provider)}…"):
        try:
            bot = _bot(repo, state.head_sha(repo), backend, provider, rag_engine)
            ans = bot.answer_query(question)
        except Exception as exc:
            st.error(f"{type(exc).__name__}: {exc}")
            return
    ans["backend"] = getattr(bot.vectors, "backend", backend)
    ans["chunks"] = len(bot.chunks)
    ans["rag_engine"] = getattr(bot, "rag_engine", rag_engine)
    st.session_state.setdefault("qa", []).insert(0, ans)


def _answer(ans: dict) -> None:
    with st.container(border=True):
        st.markdown(f"**Q.** {ans['query']}")
        st.markdown(ans["answer"])
        if ans["citations"]:
            st.html("<div class='ds-muted'>Sources: " + "".join(
                f"<span class='ds-chip'>{theme.esc(c['file'])}:{theme.esc(c['lines'])}</span>"
                for c in ans["citations"]) + "</div>")
        engine_label = "LangChain + ChromaDB" if ans.get("rag_engine") == "langchain" else "Custom RRF"
        st.caption(f"{ans['model']} · {engine_label} · {ans['latency_s']:.2f} s · {ans.get('tokens', 0):,} tokens · "
                   f"BM25 + {ans['backend']} over {ans['chunks']} chunks (RRF)")


def render() -> None:
    theme.page_header("Ask the repository", "Questions are answered only from retrieved documentation and "
                      "docstrings; every answer lists the sections it used.")
    repo = st.text_input("Repository path", value=state.repo_root(), key="qa_repo").strip().strip('"')
    c1, c2 = st.columns([2, 1])
    with c1:
        provider = st.segmented_control("Model", list(state.PROVIDER_LABELS), default=state.config()["llm"]["provider"],
                                        key="qa_provider", required=True,
                                        format_func=lambda p: f"{state.PROVIDER_LABELS[p]} · "
                                                              f"{model_for(state.config(), p)}") or "gemini"
    with c2:
        rag_engine = st.segmented_control(
            "RAG engine",
            ["custom", "langchain"],
            default="custom",
            key="qa_engine",
            required=True,
            format_func=lambda e: "LangChain + ChromaDB" if e == "langchain" else "Custom RRF",
        ) or "custom"
    problem = state.provider_problem(provider)
    if problem:
        st.error(problem, icon=":material/error:")
    if not Path(repo).is_dir():
        st.error(f"Folder not found: `{repo}`")
        return

    picked = st.pills("Try", EXAMPLES, key="qa_example", label_visibility="collapsed")
    with st.form("qa_form", clear_on_submit=False, border=False):
        q = st.text_input("Question", value=picked or "", placeholder="Ask about this codebase…")
        sent = st.form_submit_button("Ask", type="primary", disabled=bool(problem), icon=":material/send:")
    if sent and q.strip():
        _ask(repo, provider, rag_engine, q.strip())

    history = st.session_state.get("qa", [])
    if not history:
        st.info("Ask a question or pick an example above.", icon=":material/chat:")
    for ans in history[:5]:
        _answer(ans)
