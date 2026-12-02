"""AI test generator view: generate documentation-grounded pytest tests and measure coverage."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.ui import state, theme
from docsync.config import model_for
from docsync.testgen import generate_tests_for_file


def render() -> None:
    theme.page_header(
        "AI test generator",
        "Generate pytest unit tests directly from Python signatures, docstrings, and external docs, "
        "then verify syntax and coverage.",
    )
    repo = st.text_input("Repository path", value=state.repo_root(), key="tg_repo").strip().strip('"')
    target = st.text_input(
        "Target Python file (relative to repo)",
        value="examples/demo_project/client.py",
        key="tg_target",
    ).strip()
    provider = st.segmented_control(
        "Model",
        list(state.PROVIDER_LABELS),
        default=state.config()["llm"]["provider"],
        key="tg_provider",
        required=True,
        format_func=lambda p: f"{state.PROVIDER_LABELS[p]} · {model_for(state.config(), p)}",
    ) or "gemini"
    run_tests = st.checkbox("Run generated tests with pytest-cov", value=True, key="tg_run")

    problem = state.provider_problem(provider)
    if problem:
        st.error(problem, icon=":material/error:")
    if not Path(repo).is_dir():
        st.error(f"Folder not found: `{repo}`")
        return

    if st.button("Generate tests", type="primary", disabled=bool(problem), icon=":material/science:"):
        with st.spinner("Generating pytest suite from signatures and docs…"):
            try:
                res = generate_tests_for_file(
                    target,
                    repo_path=repo,
                    provider=provider,
                    cfg=state.config(provider),
                    run_pytest=run_tests,
                )
            except Exception as exc:
                st.error(f"{type(exc).__name__}: {exc}")
                return
        st.session_state["tg_last"] = res

    res = st.session_state.get("tg_last")
    if not res:
        st.info("Pick a Python module above and click **Generate tests**.", icon=":material/info:")
        return

    cols = st.columns(4)
    cols[0].metric("Symbols covered", res["symbols_count"])
    cols[1].metric("Syntax valid", "Yes" if res["syntax_ok"] else "No")
    cols[2].metric("Pytest exit", "—" if res["pytest_exit_code"] is None else str(res["pytest_exit_code"]))
    cols[3].metric("Coverage", "—" if res["coverage_pct"] is None else f"{res['coverage_pct']:.0f}%")

    st.caption(
        f"Saved to `{res['output_file']}` · {res['model']} · {res['latency_s']:.2f} s · "
        f"{res['tokens']:,} tokens"
    )
    if res["syntax_error"]:
        st.error(f"Syntax error: {res['syntax_error']}")
    st.code(res["code"], language="python")
    if res["pytest_output"]:
        with st.expander("Pytest & coverage output", expanded=True):
            st.code(res["pytest_output"], language="text")
