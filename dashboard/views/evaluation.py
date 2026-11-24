"""
Evaluation: E1 drift detection (methods M1..M4) and E2 retrieval, read from experiments/results/latest_*.json.
Only files written by `docsync evaluate` with a real provider are shown as results; smoke tests never are.
"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from dashboard.ui import theme
from docsync.config import REPO_ROOT

RESULTS = REPO_ROOT / "experiments" / "results"
PROVIDERS = ("gemini", "ollama")


@st.cache_data(ttl=60, show_spinner=False)
def _load(provider: str, mtime: float) -> dict | None:
    # mtime is part of the cache key, so a fresh `docsync evaluate` run shows up without a restart
    try:
        return json.loads((RESULTS / f"latest_{provider}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def load(provider: str) -> dict | None:
    path = RESULTS / f"latest_{provider}.json"
    data = _load(provider, path.stat().st_mtime) if path.is_file() else None
    return None if not data or data.get("smoke_test") else data


def _ci(ci: list | None) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "n/a"


def e1_table(data: dict) -> None:
    rows = []
    for mid, m in data["methods"].items():
        k = m["metrics"]
        rows.append({"Method": mid, "Description": m.get("description", ""), "TP": k["tp"], "FP": k["fp"],
                     "TN": k["tn"], "FN": k["fn"], "Precision": k["precision"],
                     "Precision 95% CI": _ci(k.get("precision_ci95")), "Recall": k["recall"],
                     "Recall 95% CI": _ci(k.get("recall_ci95")), "F1": k["f1"], "LLM calls": k.get("llm_calls", 0),
                     "Tokens in/out": f"{k.get('input_tokens', 0):,} / {k.get('output_tokens', 0):,}",
                     "s / case": k.get("seconds_per_case")})
    fmt = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Precision": fmt, "Recall": fmt, "F1": fmt, "s / case": fmt,
                                "Description": st.column_config.TextColumn(width="medium")})


def per_mutation(data: dict) -> None:
    rows = [{"Method": mid, "Mutation": mut, "n": v["n"], "Accuracy": v["correct"] / v["n"] if v["n"] else 0.0,
             "label": f"{v['correct']}/{v['n']}"}
            for mid, m in data["methods"].items() for mut, v in (m.get("per_mutation") or {}).items()]
    if not rows:
        st.caption("No per-mutation breakdown in this result file.")
        return
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(x=alt.X("Method:N", title=None, axis=alt.Axis(labelAngle=0)),
                                y=alt.Y("Mutation:N", title=None, axis=alt.Axis(labelLimit=220)))
    heat = base.mark_rect(cornerRadius=3).encode(
        color=alt.Color("Accuracy:Q", scale=alt.Scale(domain=[0, 1], range=["#3b1d24", "#1f6f46"]),
                        legend=alt.Legend(format=".0%", title="Correct")),
        tooltip=["Method", "Mutation", "label", alt.Tooltip("Accuracy:Q", format=".0%")])
    text = base.mark_text(color="#e6e8ee", fontSize=12).encode(text="label:N")
    st.altair_chart((heat + text).properties(height=max(120, 34 * df["Mutation"].nunique())), width="stretch")


def e2(data: dict) -> None:
    rc = data.get("retrieval_comparison") or {}
    modes = rc.get("modes") or {}
    if not modes:
        st.caption("No retrieval comparison in this result file.")
        return
    df = pd.DataFrame([{"Retriever": name, "Metric": metric, "Value": val}
                       for name, ms in modes.items() for metric, val in ms.items()])
    # Grouped bars (one chart, no facets) so the shared 0..1 axis never clips inside a narrow column
    chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=3)
             .encode(x=alt.X("Metric:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Retriever:N",
                     y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title=None),
                     color=alt.Color("Retriever:N", legend=alt.Legend(orient="bottom", title=None)),
                     tooltip=["Retriever", "Metric", alt.Tooltip("Value:Q", format=".3f")])
             .properties(height=240))
    left, right = st.columns(2)
    left.dataframe(pd.DataFrame(modes).T, width="stretch",
                   column_config={c: st.column_config.NumberColumn(format="%.3f") for c in df["Metric"].unique()})
    left.caption(f"Pool: {rc.get('pool_size', '?')} doc sections · vector backend: {rc.get('vector_backend', '?')}")
    right.altair_chart(chart, width="stretch")


def comparison(runs: dict[str, dict]) -> None:
    rows = [{"Provider": f"{p} · {d.get('model')}", "Method": mid, "F1": m["metrics"]["f1"],
             "Precision": m["metrics"]["precision"], "Recall": m["metrics"]["recall"]}
            for p, d in runs.items() for mid, m in d["methods"].items()]
    df = pd.DataFrame(rows)
    # One chart per metric in columns instead of an Altair facet, so it fits a 1366 px projector
    for col, metric in zip(st.columns(3), ("F1", "Precision", "Recall")):
        chart = (alt.Chart(df).mark_bar(cornerRadiusEnd=2).encode(
            x=alt.X("Method:N", title=None, axis=alt.Axis(labelAngle=0)), xOffset="Provider:N",
            y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]), title=None),
            color=alt.Color("Provider:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=260)),
            tooltip=["Provider", "Method", alt.Tooltip(f"{metric}:Q", format=".2f")])
            .properties(height=220, title=metric))
        col.altair_chart(chart, width="stretch")
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={m: st.column_config.NumberColumn(format="%.2f") for m in ("F1", "Precision", "Recall")})


def _empty() -> None:
    st.info("No evaluation result yet. Run the benchmark, then reload this page:", icon=":material/science:")
    st.code("docsync evaluate --provider gemini\ndocsync evaluate --provider ollama", language="powershell")
    st.caption("Results are written to experiments/results/latest_<provider>.json. Smoke-test runs with the "
               "scripted model are never shown here.")


def render() -> None:
    theme.page_header("Evaluation", "Drift detection (E1) and retrieval quality (E2) from the latest benchmark "
                      "run of each provider.")
    runs = {p: d for p in PROVIDERS if (d := load(p))}
    if not runs:
        _empty()
        smoke = [p for p in PROVIDERS if (RESULTS / f"latest_{p}.json").is_file()]
        if smoke:
            st.caption(f"Not shown: latest_{smoke[0]}.json is a smoke test (scripted model) or could not be read.")
        return
    tab_names = [f"{p.capitalize()} · {d.get('model')}" for p, d in runs.items()]
    if len(runs) == 2:
        tab_names.append("Gemini vs Ollama")
    tabs = st.tabs(tab_names)
    for tab, data in zip(tabs, runs.values()):
        with tab:
            st.caption(f"{data.get('experiment_id')} · {data.get('timestamp')} · split {data.get('split')} · "
                       f"{data.get('case_count')} cases ({data.get('positives')} drift / "
                       f"{data.get('negatives')} no-drift) · doc pool {data.get('doc_pool_size')}")
            st.markdown("#### E1 · drift detection")
            e1_table(data)
            st.caption(f"Small sample (n = {data.get('case_count')}): read the 95% Wilson intervals, not only the "
                       "point estimates. Differences inside overlapping intervals are not significant.")
            st.markdown("#### Correct decisions per mutation type")
            per_mutation(data)
            st.markdown("#### E2 · retrieval")
            e2(data)
    if len(runs) == 2:
        with tabs[-1]:
            st.caption("Same benchmark cases, two judge models.")
            comparison(runs)
    missing = [p for p in PROVIDERS if p not in runs]
    for p in missing:
        st.caption(f"No {p} result yet: `docsync evaluate --provider {p}`")
