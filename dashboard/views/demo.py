"""
Live Demo: builds a real 3-commit git repo on the spot and checks C0->C1 (harmless refactor) and C1->C2
(breaking change, docs untouched). Nothing is pre-recorded; the fix is applied with real `git apply`.
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from dashboard.ui import results, state, theme
from docsync.demo import build_demo_repo
from docsync.pipeline import run_check
from docsync.report.patch import extract_unified_patches, write_or_apply_patch

COMMITS = {"C0": "Baseline: code and docs agree (timeout=30, retries=3)",
           "C1": "Internal refactor, no API change",
           "C2": "Breaking: timeout 30 → 60, retries renamed max_retries; docs untouched"}


def _run(mode: str, provider: str) -> None:
    cfg = state.config(provider)
    repo = state.fresh_demo_dir()
    with st.status("Running the live demo", expanded=True) as box:
        bar = st.progress(0.0, text="Building demo repository")
        try:
            shas = build_demo_repo(repo)
            st.write(f"· Built git repo with 3 commits at `{repo}`")
            out = {}
            for n, (name, base, head) in enumerate((("step1", "C0", "C1"), ("step2", "C1", "C2"))):
                def progress(msg: str, frac: float, n: int = n, base: str = base, head: str = head) -> None:
                    bar.progress(min(1.0, (n + frac) / 2), text=f"{base} → {head}: {msg}")

                st.write(f"· Checking {base} → {head} ({mode} mode)")
                out[name] = run_check(str(repo), shas[base], shas[head], cfg, mode=mode, progress=progress)
        except Exception as exc:
            box.update(label="Live demo failed", state="error")
            st.error(f"{type(exc).__name__}: {exc}")
            return
        total = sum(r.timings.get("total_seconds", 0) for r in out.values())
        box.update(label=f"Live demo finished: 2 checks in {total:.1f} s", state="complete", expanded=False)
    st.session_state["demo"] = {"repo": str(repo), "shas": shas, "mode": mode, "provider": provider, **out,
                                "apply": None, "recheck": None}


def _step_card(title: str, res, expect: str) -> None:
    c = results.counts(res)
    with st.container(border=True):
        st.markdown(f"**{title}**")
        if c["DRIFT"]:
            st.markdown(f"### :red[{c['DRIFT']} drift] found")
        else:
            st.markdown("### :green[No drift]")
        st.caption(f"Expected: {expect}")
        m = st.columns(3)
        m[0].metric("Symbols", len(res.changed_symbols))
        m[1].metric("Pairs", len(res.items))
        m[2].metric("Time", f"{res.timings.get('total_seconds', 0):.2f} s")
        for it in res.items:
            st.markdown(f"{results.item_title(it)}")
        for w in res.warnings:
            st.caption(f"Note: {w}")
        results.cost(res)


def _timeline(shas: dict[str, str]) -> None:
    cols = st.columns(3)
    for col, (tag, msg) in zip(cols, COMMITS.items()):
        col.html(theme.card(tag, msg, f"commit {shas[tag][:7]}"))


def _apply(demo: dict) -> None:
    repo = Path(demo["repo"])
    status = write_or_apply_patch(demo["step2"], str(repo.parent / "docsync_fix.patch"), apply=True,
                                  repo_path=str(repo))
    if status["applied"]:
        state.git(repo, "commit", "-q", "-am", "C3: DocSync documentation fix")
        demo["shas"]["C3"] = state.git(repo, "rev-parse", "HEAD")
    demo["apply"] = {**status, "log": state.git(repo, "log", "--oneline"),
                     "stat": state.git(repo, "show", "--stat", "--oneline", "HEAD") if status["applied"] else ""}


def _recheck(demo: dict) -> None:
    cfg = state.config(demo["provider"])
    demo["recheck"] = state.run_with_status(
        "Re-checking C1 → C3 (code change + applied fix)",
        lambda p: run_check(demo["repo"], demo["shas"]["C1"], demo["shas"]["C3"], cfg, mode=demo["mode"],
                            progress=p))


def _fix_section(demo: dict) -> None:
    patch = extract_unified_patches(demo["step2"], repo_path=demo["repo"])
    st.subheader("Proposed fix")
    if not patch:
        st.info("No automatic patch for this run (repairs flagged for review are not auto-applied).")
        return
    st.caption("A git-apply-able patch generated from the evidence. Only documentation lines are touched.")
    st.code(patch, language="diff")
    applied = demo.get("apply")
    if applied is None:
        if st.button("Apply fix with git apply", type="primary", icon=":material/build:"):
            with st.spinner("git apply --check, then git apply"):
                _apply(demo)
            st.rerun()
        return
    if applied["applied"]:
        st.success(f"Applied to {', '.join(applied['files'])} and committed as C3.", icon=":material/check:")
    else:
        st.error(f"Patch not applied: {applied.get('error', 'unknown error')}")
    left, right = st.columns(2)
    with left:
        st.markdown("**`git log --oneline`**")
        st.code(applied["log"], language="text")
    with right:
        if applied["stat"]:
            st.markdown("**`git show --stat HEAD`**")
            st.code(applied["stat"], language="text")
    if applied["applied"]:
        if demo.get("recheck") is None:
            if st.button("Verify: re-check C1 → C3", icon=":material/fact_check:"):
                _recheck(demo)
                st.rerun()
        else:
            rc = demo["recheck"]
            c = results.counts(rc)
            verdict = ":green[all documentation now matches the code]" if not c["DRIFT"] \
                else f":red[{c['DRIFT']} drift still reported]"
            st.markdown(f"**Re-check C1 → C3:** {verdict} · {c['MATCH']} match, {len(rc.items)} pairs, "
                        f"{rc.timings.get('total_seconds', 0):.2f} s")
            # Remaining drift is shown, not hidden: prose the patch could not rewrite needs a human edit
            for it in rc.items:
                if it.decision.decision == "DRIFT":
                    st.markdown(f"{results.item_title(it)}  \n{it.decision.reason}")


def render() -> None:
    theme.page_header("Live demo", "A real git repository is built now, then DocSync checks two commits: a "
                      "harmless refactor and a breaking change whose docs were not updated.")
    mode, provider = state.run_controls("demo")
    problem = state.provider_problem(provider) if mode == "full" else None
    if problem:
        st.error(problem, icon=":material/error:")
    if st.button("Run live demo", type="primary", disabled=bool(problem), icon=":material/play_arrow:"):
        _run(mode, provider)

    demo = st.session_state.get("demo")
    if not demo:
        st.info("Press **Run live demo**. Fast mode takes about a second. Full mode calls the selected LLM once "
                "per documentation section plus once per repair, so its time is set by the model's current "
                "latency (the result shows the measured time and calls).", icon=":material/info:")
        return

    who = "rule engine" if demo["mode"] == "fast" else state.PROVIDER_LABELS[demo["provider"]]
    st.caption(f"Last run: {demo['mode']} mode · {who} · repo `{demo['repo']}`")
    _timeline(demo["shas"])
    left, right = st.columns(2)
    with left:
        _step_card("C0 → C1 · refactor", demo["step1"], "no drift (behaviour unchanged)")
    with right:
        _step_card("C1 → C2 · breaking change", demo["step2"], "drift in docs/usage.md and the docstring")

    drift = [it for it in demo["step2"].items if it.decision.decision == "DRIFT"]
    if drift:
        st.subheader("Evidence for each drift")
        st.caption("E1 old code and E2 new code come from git; D1 is the documentation section that was judged.")
        for n, it in enumerate(drift):
            with st.expander(results.item_title(it), expanded=n == 0):
                results.item_detail(it)
    _fix_section(demo)
    st.subheader("Downloads")
    results.downloads(demo["step2"], "demo", demo["repo"])
