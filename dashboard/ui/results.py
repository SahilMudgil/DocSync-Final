"""
Renderers for a RunResult: summary metrics, decision table, per-item evidence, warnings, cost, downloads.
Every number on screen is read from the RunResult itself.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard.ui import theme
from docsync.models import DriftItemResult, RunResult
from docsync.rag.evidence import build_evidence
from docsync.report.markdown_report import generate_markdown_report
from docsync.report.patch import extract_unified_patches

_MD_BADGE = {"DRIFT": ":red-badge[DRIFT]", "MATCH": ":green-badge[MATCH]",
             "UNCERTAIN": ":orange-badge[UNCERTAIN]", "MODEL_ERROR": ":gray-badge[MODEL ERROR]"}


def counts(result: RunResult) -> dict[str, int]:
    out = {k: 0 for k in theme.DECISION_ORDER}
    for it in result.items:
        out[it.decision.decision] += 1
    return out


def judge_label(result: RunResult) -> str:
    return "AST rule engine (no LLM)" if result.provider == "rules" else f"{result.provider} · {result.model}"


def summary(result: RunResult) -> None:
    c = counts(result)
    cols = st.columns(5)
    cols[0].metric("Symbols", len(result.changed_symbols), help="Changed functions (scan: audited functions)")
    cols[1].metric("Pairs", len(result.items), help="(symbol, doc section) pairs judged")
    cols[2].metric("Drift", c["DRIFT"])
    cols[3].metric("Match", c["MATCH"])
    cols[4].metric("Time", f"{result.timings.get('total_seconds', 0):.2f} s")
    st.html(f'<div class="ds-muted">Judge: <b>{theme.esc(judge_label(result))}</b> · mode <b>{result.mode}</b> · '
            f'retrieval: {theme.esc(result.retrieval_mode)}</div>')


def item_title(it: DriftItemResult) -> str:
    doc = it.candidate_doc
    return (f"{_MD_BADGE[it.decision.decision]} `{it.changed_symbol.symbol.name}()` → "
            f"`{doc.file}:{doc.start_line}-{doc.end_line}` · {doc.kind.replace('_', ' ')}")


def _ordered(result: RunResult) -> list[DriftItemResult]:
    """Drift first, then uncertain, errors, matches (stable within a group)."""
    return sorted(result.items, key=lambda it: theme.DECISION_ORDER.index(it.decision.decision))


def table(result: RunResult) -> None:
    rows = [{"Decision": it.decision.decision, "Symbol": it.changed_symbol.symbol.name,
             "Documentation": f"{it.candidate_doc.file}:{it.candidate_doc.start_line}",
             "Kind": it.candidate_doc.kind, "Confidence": it.decision.confidence, "By": it.decision.source,
             "Reason": it.decision.reason} for it in _ordered(result)]
    if not rows:
        return
    df = pd.DataFrame(rows)
    styled = df.style.map(lambda v: f"color: {theme.DECISION_COLORS.get(v, '')}; font-weight: 600",
                          subset=["Decision"])
    st.dataframe(styled, hide_index=True, width="stretch", height=min(38 + 35 * len(rows), 360),
                 column_config={"Confidence": st.column_config.ProgressColumn(format="%.2f", min_value=0,
                                                                              max_value=1),
                                "Reason": st.column_config.TextColumn(width="large")})


def _evidence_block(eid: str, label: str, file: str, start: int, end: int, text: str, lang: str) -> None:
    st.html(f'<div class="ds-evhead"><b>{eid}</b> · {theme.esc(label)} · {theme.esc(file)}:{start}-{end}</div>')
    st.code(text, language=lang, height=min(320, 28 + 19 * text.count("\n")) if text.count("\n") > 3 else "content")


def item_detail(it: DriftItemResult) -> None:
    d = it.decision
    st.markdown(f"**Reason.** {d.reason}")
    meta = (f'Confidence <b>{d.confidence:.2f}</b> · decided by <b>{theme.esc(d.source)}</b>'
            f' &nbsp; Evidence cited: {theme.chips(d.evidence_ids) or "none"}'
            f' &nbsp; Retrieval ranks: {theme.chips(it.retrieval_ranks) or "none"}')
    st.html(f'<div class="ds-muted">{meta}</div>')

    ev = {e.id: e for e in build_evidence(it.changed_symbol, it.candidate_doc, [])}
    left, right = st.columns(2)
    with left:
        code_ids = [k for k in ("E2", "E1") if k in ev]
        tabs = st.tabs([f"{k} · {'new code' if k == 'E2' else 'old code'}" for k in code_ids])
        for tab, k in zip(tabs, code_ids):
            with tab:
                e = ev[k]
                _evidence_block(k, e.kind.replace("_", " "), e.file, e.start_line, e.end_line, e.text, "python")
    with right:
        e = ev["D1"]
        st.tabs(["D1 · documentation"])
        _evidence_block("D1", it.candidate_doc.kind.replace("_", " "), e.file, e.start_line, e.end_line, e.text,
                        "python" if it.candidate_doc.kind == "docstring" else "markdown")

    for chk in it.example_checks:
        note = "; ".join(chk.details) or "code example parses and names resolve"
        fn = {"PASS": st.success, "WARN": st.warning, "FAIL": st.error}.get(chk.status, st.info)
        fn(f"Example check {chk.status} (code block {chk.block_index}): {note}")

    if it.repair:
        flag = " · needs human review" if it.repair.needs_review else ""
        st.markdown(f"**Proposed fix**{flag}")
        st.code(it.repair.file_diff or it.repair.unified_diff, language="diff")


def items(result: RunResult, limit: int = 25, only_flagged_first: bool = True) -> None:
    ordered = _ordered(result) if only_flagged_first else list(result.items)
    for n, it in enumerate(ordered[:limit]):
        with st.expander(item_title(it), expanded=(n == 0 and it.decision.decision == "DRIFT")):
            item_detail(it)
    if len(ordered) > limit:
        st.caption(f"Showing {limit} of {len(ordered)} pairs (drift first). Download the JSON for all of them.")


def warnings(result: RunResult) -> None:
    for w in result.warnings:
        st.warning(w, icon=":material/info:")


def cost(result: RunResult) -> None:
    t, u = result.timings, result.token_usage or {}
    stages = " · ".join(f"{k.removesuffix('_s')} {t[k]:.2f} s" for k in ("diff_s", "index_s", "retrieval_s",
                                                                            "judge_s") if k in t)
    if result.provider == "rules":
        tokens = "0 LLM calls (rule engine)"
    else:
        by_model = ", ".join(f"{m}: {n}" for m, n in (u.get("by_model") or {}).items())
        tokens = (f"{u.get('llm_calls', 0)} LLM calls · {u.get('input_tokens', 0):,} in / "
                  f"{u.get('output_tokens', 0):,} out tokens" + (f" · {by_model}" if by_model else "")
                  + (f" · {u['llm_errors']} errors" if u.get("llm_errors") else "")
                  + (f" · ${u['cost_usd']}" if "cost_usd" in u else ""))
    st.caption(f"Timings: {stages or 'n/a'}  |  {tokens}")


def downloads(result: RunResult, key: str, repo_path: str | None = None) -> None:
    # With the repo path every fix to one file goes into a single diff, so the patch applies cleanly
    patch = extract_unified_patches(result, repo_path=repo_path)
    c1, c2, c3 = st.columns(3)
    c1.download_button("JSON result", result.model_dump_json(indent=2), f"docsync_{result.run_id}.json",
                       "application/json", key=f"{key}_json", width="stretch", icon=":material/data_object:")
    c2.download_button("Markdown report", generate_markdown_report(result), f"docsync_{result.run_id}.md",
                       "text/markdown", key=f"{key}_md", width="stretch", icon=":material/description:")
    c3.download_button("Fix patch", patch or "", f"docsync_{result.run_id}.patch", "text/x-diff",
                       key=f"{key}_patch", width="stretch", disabled=not patch, icon=":material/difference:")


def full(result: RunResult, key: str, limit: int = 25, repo_path: str | None = None) -> None:
    """Complete result view used by the Check and Scan pages."""
    summary(result)
    warnings(result)
    if not result.items:
        st.info("No documentation pair was judged: no changed function with a contract change, or nothing "
                "documents the changed symbols.", icon=":material/check_circle:")
    table(result)
    items(result, limit=limit)
    cost(result)
    downloads(result, key, repo_path)
