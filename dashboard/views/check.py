"""Check a repository: run_check between two refs of any local git repo (default: DocSync itself)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.ui import results, state, theme
from docsync.pipeline import run_check


def _ref_picker(label: str, commits: list[tuple[str, str]], default: str, key: str) -> str:
    """Pick a recent commit or type any ref (branch, tag, HEAD~3)."""
    options = [default] + [sha for sha, _ in commits if sha != default]
    subjects = dict(commits)
    choice = st.selectbox(label, options + ["Other ref…"], key=key,
                          format_func=lambda s: s if s not in subjects else f"{s} · {subjects[s][:60]}")
    if choice == "Other ref…":
        return st.text_input(f"{label} (any git ref)", value=default, key=f"{key}_custom").strip()
    return choice


def render() -> None:
    theme.page_header("Check a repository", "Compare two commits: DocSync finds functions whose contract "
                      "changed and judges every doc section that still describes them.")
    repo = st.text_input("Repository path", value=state.repo_root(), key="check_repo").strip().strip('"')
    if not Path(repo).is_dir():
        st.error(f"Folder not found: `{repo}`")
        return
    commits = state.recent_commits(repo)
    if not commits:
        st.error("This folder is not a git repository with commits (`git log` failed).")
        return
    c1, c2 = st.columns(2)
    with c1:
        base = _ref_picker("Base", commits, "HEAD~1", "check_base")
    with c2:
        head = _ref_picker("Head", commits, "HEAD", "check_head")
    mode, provider = state.run_controls("check")
    problem = state.provider_problem(provider) if mode == "full" else None
    if problem:
        st.error(problem, icon=":material/error:")

    if st.button("Run check", type="primary", disabled=bool(problem) or not base or not head,
                 icon=":material/play_arrow:"):
        cfg = state.config(provider)
        res = state.run_with_status(f"Checking {base} → {head} ({mode} mode)",
                                    lambda p: run_check(repo, base, head, cfg, mode=mode, progress=p))
        if res is not None:
            st.session_state["check"] = res
            st.session_state["check_result_repo"] = repo

    res = st.session_state.get("check")
    if res is None:
        st.info("Pick two refs and press **Run check**. With no Python contract change between them the result is "
                "empty, which is the correct answer.", icon=":material/info:")
        return
    st.caption(f"Result for `{res.repo}` {res.base[:7]} → {res.head[:7]} · created {res.created_at}")
    results.full(res, "check", repo_path=st.session_state.get("check_result_repo"))
