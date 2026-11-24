"""Doc health scan: judge every documented function in the working tree (no diff needed)."""

from __future__ import annotations

from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.ui import results, state, theme
from docsync.pipeline import health_summary, run_scan


def _gauge(score: float | None) -> None:
    if score is None:
        st.metric("Health score", "n/a", help="No pair was judged MATCH or DRIFT, so there is no score.")
        return
    st.metric("Health score", f"{score:.1f} / 100", help="Share of judged pairs (MATCH + DRIFT) that match.")
    color = "#4ade80" if score >= 90 else "#fbbf24" if score >= 70 else "#f87171"
    st.html(f'<div style="height:8px;border-radius:4px;background:#1c2029;overflow:hidden" role="img" '
            f'aria-label="health {score:.0f} percent"><div style="width:{score}%;height:100%;'
            f'background:{color}"></div></div>')


def _drift_chart(by_file: dict[str, int]) -> None:
    if not by_file:
        st.success("No drift in any file.", icon=":material/check_circle:")
        return
    df = pd.DataFrame({"file": list(by_file), "drift": list(by_file.values())})
    chart = (alt.Chart(df).mark_bar(color="#f87171", cornerRadiusEnd=3)
             .encode(x=alt.X("drift:Q", title="Drifted pairs", axis=alt.Axis(tickMinStep=1)),
                     y=alt.Y("file:N", sort="-x", title=None, axis=alt.Axis(labelLimit=320)),
                     tooltip=["file", "drift"])
             .properties(height=max(80, 28 * len(df))))
    st.altair_chart(chart, width="stretch")


def render() -> None:
    theme.page_header("Documentation health scan", "Audit the whole working tree: every documented function "
                      "is checked against the docs that mention it.")
    repo = st.text_input("Repository path", value=state.repo_root(), key="scan_repo").strip().strip('"')
    mode, provider = state.run_controls("scan")
    limit = st.columns(4)[0].number_input("Max functions", min_value=1, max_value=500, value=20, step=5,
                                          help="Full mode makes one LLM call per pair; keep it small live.")
    problem = state.provider_problem(provider) if mode == "full" else None
    if problem:
        st.error(problem, icon=":material/error:")
    if not Path(repo).is_dir():
        st.error(f"Folder not found: `{repo}`")
        return
    if st.button("Run scan", type="primary", disabled=bool(problem), icon=":material/troubleshoot:"):
        cfg = state.config(provider)
        res = state.run_with_status(f"Scanning up to {int(limit)} functions ({mode} mode)",
                                    lambda p: run_scan(repo, cfg, mode=mode, progress=p, limit=int(limit)))
        if res is not None:
            st.session_state["scan"] = res

    res = st.session_state.get("scan")
    if res is None:
        st.info("Press **Run scan**. Fast mode needs no LLM; full mode makes one call per (function, doc) pair.",
                icon=":material/info:")
        return
    h = health_summary(res)
    left, right = st.columns([1, 2])
    with left:
        _gauge(h["health_score"])
        c = h["counts"]
        st.html("".join(f'<div style="margin:6px 0">{theme.badge(k)} <b>{c[k]}</b></div>'
                        for k in theme.DECISION_ORDER))
        secs = res.timings.get("total_seconds", 0)
        st.caption(f"{h['symbols_checked']} functions · {h['pairs']} pairs · {secs:.2f} s")
    with right:
        st.markdown("**Drift by documentation file**")
        _drift_chart(h["drift_by_file"])
    results.warnings(res)
    st.subheader("Findings")
    results.table(res)
    results.items(res, limit=20)
    results.cost(res)
    results.downloads(res, "scan")
