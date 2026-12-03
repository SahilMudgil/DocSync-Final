"""System: what is live on this machine right now, the configured models and the pipeline architecture."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.ui import state, theme
from docsync.config import model_for
from docsync.watch import append_jsonl, check_services_health, read_recent_jsonl

# (stage, detail) in pipeline order. HTML boxes wrap on a narrow projector, unlike a wide graph that shrinks.
PIPELINE = [
    ("git diff", "base → head"),
    ("AST parse", "functions whose contract changed"),
    ("Hybrid retrieval", "BM25 + MiniLM/FAISS + code search, fused by RRF (k = 60)"),
    ("Numbered evidence", "E1 old code · E2 new code · E3+ callers · D1 doc"),
    ("Hybrid judge", "AST rules (exact facts) + LLM; proven drift is never overruled"),
    ("Repair patch", "git apply, documentation lines only"),
    ("CI outputs", "PR comment · line annotations · Sweep issue"),
]


def _pipeline() -> str:
    steps = [f'<div class="ds-step"><b>{theme.esc(a)}</b><small>{theme.esc(b)}</small></div>' for a, b in PIPELINE]
    return '<div class="ds-flow">' + '<span class="ds-arrow" aria-hidden="true">→</span>'.join(steps) + "</div>"


def _gemini(s: dict) -> None:
    g = s["gemini"]
    with st.container(border=True):
        st.markdown(f"**Gemini** · `{g['model']}`")
        if not g["available"]:
            st.error("No key configured. Add `GEMINI_API_KEY=...` to `.env` in the DocSync folder "
                     "(extra keys as `GEMINI_API_KEY_2`, `_3`, … are rotated on quota errors).")
            return
        st.markdown(f"{g['keys']} API key(s) loaded (values are never displayed).")
        rows = [{"Slot": k["slot"], "State": "disabled" if k["disabled"] else
                 (f"resting {k['resting_s']:.0f} s" if k["resting_s"] else "ready")} for k in g.get("key_slots", [])]
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch")


def _ollama(s: dict) -> None:
    o = s["ollama"]
    with st.container(border=True):
        st.markdown(f"**Ollama (local GPU)** · `{o['model']}`")
        if not o["reachable"]:
            st.error(f"Not reachable at {o['url']}. Start it with `./start.ps1` (portable Ollama on the GPU) or "
                     "`ollama serve`.")
            return
        st.markdown(f"Running at `{o['url']}`.")
        if o["available"]:
            st.success(f"`{o['model']}` is pulled and ready.", icon=":material/check:")
        else:
            st.warning(f"`{o['model']}` is not pulled: `ollama pull {o['model']}`")
        st.caption("Pulled models: " + (", ".join(o["models"]) or "none"))


def _embeddings() -> None:
    w = state.embedding_warmup()
    cfg = state.config()
    with st.container(border=True):
        st.markdown(f"**Dense embeddings** · `{cfg['retrieval']['embedding_model']}`")
        ready = f"Loaded in the background ({w['seconds']} s)." if (w["seconds"] or 0) >= 0.5 else "Loaded."
        if w.get("index_chunks"):
            ready += f" This repo's dense index is pre-built ({w['index_chunks']} chunks)."
        msg = {"ready": ready + " Full mode uses BM25 + dense + code search.",
               "loading": "Loading in the background. Fast mode and Gemini/Ollama work meanwhile.",
               "unavailable": "Not installed; vector retrieval falls back to TF-IDF.",
               "failed": f"Failed to load: {w['error']}. Vector retrieval falls back to TF-IDF."}[w["state"]]
        (st.success if w["state"] == "ready" else st.info if w["state"] == "loading" else st.warning)(msg)
        if w["state"] == "loading" and st.button("Refresh", key="emb_refresh"):
            st.rerun()


def render() -> None:
    theme.page_header("System", "Live status of every model DocSync can use on this machine, and how a "
                      "check flows through the pipeline.")
    if st.button("Re-probe providers", icon=":material/refresh:"):
        state.status.clear()
    s = state.status()
    c1, c2, c3 = st.columns(3)
    with c1:
        _gemini(s)
    with c2:
        _ollama(s)
    with c3:
        _embeddings()

    cfg = state.config()
    st.subheader("Configuration")
    llm, ret = cfg["llm"], cfg["retrieval"]
    cards = [("Default judge", f"{llm['provider']} · {model_for(cfg)}"),
             ("Gemini fallbacks (HTTP 503 only)", ", ".join(llm.get("fallback_models", {}).get("gemini", [])) or "-"),
             ("LLM call cap per run", str(llm["max_calls_per_run"])),
             ("Retrieval", f"top-k {ret['top_k']} · RRF k = {ret['rrf_k']} · backend {ret['embedding_backend']}"),
             ("Prompt versions", f"judge {cfg['prompts']['judge']} · repair {cfg['prompts']['repair']}"),
             ("Temperature", str(llm["temperature"]))]
    cols = st.columns(3)
    for n, (k, v) in enumerate(cards):
        cols[n % 3].html(theme.card(k, v))
    st.caption("From config/default.yaml, overridden by DOCSYNC_* variables in the environment or .env.")

    st.subheader("Pipeline")
    st.html(_pipeline())
    st.caption("Fast mode skips the LLM and dense vectors (rules + BM25 + TF-IDF). Full mode runs everything; a "
               "contradiction proven by the rules is reported as DRIFT even if the model disagrees.")

    _watchdog_monitoring(cfg)


def _watchdog_monitoring(cfg: dict) -> None:
    st.subheader("Watchdog & Production Monitoring")
    root = Path(state.repo_root())
    health_log = root / ".docsync_cache" / "service_health.jsonl"
    file_log = root / ".docsync_cache" / "watchdog_events.jsonl"

    if st.button("Run Watchdog health probe", icon=":material/monitor_heart:", key="wd_probe"):
        snap = check_services_health(cfg)
        append_jsonl(health_log, snap)
        st.session_state["wd_health"] = snap

    snap = st.session_state.get("wd_health")
    if snap is None:
        recent_health = read_recent_jsonl(health_log, limit=1)
        snap = recent_health[0] if recent_health else check_services_health(cfg)

    status_badge = "🟢 healthy" if snap["overall_status"] == "healthy" else "🟡 degraded"
    st.caption(f"Overall status: **{status_badge}** · Checked at `{snap['timestamp']}` · CLI daemon: "
               "`docsync watch --repo .`")
    rows = [
        {
            "Service": svc["service"],
            "Status": svc["status"],
            "Latency": f"{svc['latency_ms']:.1f} ms" if svc["latency_ms"] is not None else "—",
            "Detail": svc["detail"],
        }
        for svc in snap["services"]
    ]
    st.dataframe(rows, hide_index=True, width="stretch")

    events = read_recent_jsonl(file_log, limit=10)
    if events:
        st.markdown("**Recent Watchdog file events**")
        ev_rows = [
            {
                "Time": ev.get("timestamp", ""),
                "File": ev.get("file", ""),
                "Status": ev.get("status", ""),
                "Drift": ev.get("drift_count", 0),
                "Match": ev.get("match_count", 0),
            }
            for ev in events
        ]
        st.dataframe(ev_rows, hide_index=True, width="stretch")
    else:
        st.info("No live file-watch events yet. Run `docsync watch --repo .` in a terminal to monitor saves.",
                icon=":material/visibility:")
