"""
DocSync dashboard entry point: `streamlit run dashboard/streamlit_app.py`.
Sets up the page, starts the embedding warm-up thread, draws the live model status in the sidebar and routes
to one module per page in dashboard/views/.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # `streamlit run` puts only dashboard/ on sys.path
    sys.path.insert(0, str(REPO_ROOT))

import streamlit as st  # noqa: E402

from dashboard.ui import state, theme  # noqa: E402
from dashboard.views import ask, check, demo, evaluation, scan, system, testgen  # noqa: E402
from docsync import __version__  # noqa: E402

st.set_page_config(page_title="DocSync", page_icon=":material/sync_alt:", layout="wide",
                   initial_sidebar_state="expanded")
theme.inject_css()
state.prefer_ipv4_ollama()
warm = state.embedding_warmup()  # returns at once; the model loads in a daemon thread


def sidebar_status() -> None:
    s = state.status()
    g, o = s["gemini"], s["ollama"]
    lamps = [
        theme.lamp("Gemini", "ok" if g["available"] else "down",
                   f"{g['keys']} key(s) · {g['model']}" if g["available"] else "no key in .env"),
        theme.lamp("Ollama", "ok" if o["available"] else ("warn" if o["reachable"] else "down"),
                   f"up · {o['model']}" if o["available"] else
                   ("up · model not pulled" if o["reachable"] else "down · run start.ps1")),
        theme.lamp("Embeddings", {"ready": "ok", "loading": "warn"}.get(warm["state"], "down"),
                   {"ready": "MiniLM ready", "loading": "loading…"}.get(warm["state"], "TF-IDF fallback")),
    ]
    with st.sidebar:
        st.html('<div style="font-weight:650;font-size:1.05rem;margin-bottom:2px">DocSync</div>'
                '<div class="ds-muted" style="margin-bottom:10px">Documentation drift detection in CI/CD</div>')
        st.caption("LIVE STATUS")
        st.html("".join(lamps))
        st.caption(f"v{__version__} · status refreshes every 15 s")


pages = [
    st.Page(demo.render, title="Live demo", icon=":material/play_circle:", default=True),
    st.Page(check.render, title="Check a repository", icon=":material/difference:", url_path="check"),
    st.Page(scan.render, title="Doc health scan", icon=":material/monitor_heart:", url_path="scan"),
    st.Page(ask.render, title="Ask the repo", icon=":material/forum:", url_path="ask"),
    st.Page(testgen.render, title="AI test generator", icon=":material/science:", url_path="testgen"),
    st.Page(evaluation.render, title="Evaluation", icon=":material/analytics:", url_path="evaluation"),
    st.Page(system.render, title="System", icon=":material/dns:", url_path="system"),
]
nav = st.navigation(pages)
sidebar_status()
nav.run()
