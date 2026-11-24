"""
Live before/after demonstration on a real git repository built on the spot.
Input: mode (fast = rule engine, full = LLM), optional provider, output folder.
Output: a git repo in <out>/demo_repo with three commits, and real artifacts in <out>/: check JSON + Markdown for
each step, a git-apply-able fix patch, and the repo after the fix is applied. Nothing is pre-recorded:
every decision is computed by the pipeline from the commits below.
  C0 baseline: code and docs agree (timeout=30, retries=3, raises ValueError)
  C1 refactor: internal rename + comment, no contract change         -> expected: no drift
  C2 breaking: timeout 30->60, retries renamed max_retries, docs untouched -> expected: drift + fixes
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable

from docsync.config import load_config
from docsync.pipeline import run_check
from docsync.report.markdown_report import generate_markdown_report
from docsync.report.patch import write_or_apply_patch

C0_CLIENT = '''"""HTTP client helpers for the weather service."""


def fetch_data(url: str, timeout: int = 30, retries: int = 3) -> dict:
    """Fetch JSON from the weather API.

    Args:
        url: Endpoint to call.
        timeout: Seconds to wait for a response. Defaults to 30.
        retries: How many times to retry a failed call. Defaults to 3.

    Raises:
        ValueError: If url is empty.
    """
    if not url:
        raise ValueError("url must not be empty")
    response = {"url": url, "timeout": timeout, "retries": retries}
    return response
'''

C1_CLIENT = C0_CLIENT.replace(
    '    response = {"url": url, "timeout": timeout, "retries": retries}\n    return response\n',
    '    # Build the request payload in one place\n'
    '    payload = {"url": url, "timeout": timeout, "retries": retries}\n    return payload\n',
)

C2_CLIENT = (C1_CLIENT
             .replace("timeout: int = 30, retries: int = 3", "timeout: int = 60, max_retries: int = 3")
             .replace('"retries": retries}', '"retries": max_retries}'))

USAGE_MD = '''# Weather client

## Fetching data

Call `fetch_data(url)` to get the current forecast. The `timeout` parameter defaults to 30 seconds,
and failed calls are retried; `retries` defaults to 3.

```python
from client import fetch_data

forecast = fetch_data("https://api.example.com/today", timeout=10, retries=5)
```

## Errors

`fetch_data` raises `ValueError` when the URL is empty.
'''


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def build_demo_repo(repo: Path) -> dict[str, str]:
    """Create the three-commit demo repository and return {C0, C1, C2: sha}."""
    if repo.exists():
        shutil.rmtree(repo, ignore_errors=True)
    (repo / "docs").mkdir(parents=True)
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.name", "DocSync Demo")
    _git(repo, "config", "user.email", "demo@docsync.local")
    _git(repo, "config", "core.autocrlf", "false")
    shas = {}
    for tag, client, msg in (("C0", C0_CLIENT, "C0: client and docs agree"),
                             ("C1", C1_CLIENT, "C1: internal refactor (no API change)"),
                             ("C2", C2_CLIENT, "C2: timeout 30->60, rename retries->max_retries")):
        (repo / "client.py").write_text(client, encoding="utf-8", newline="\n")
        if tag == "C0":
            (repo / "docs" / "usage.md").write_text(USAGE_MD, encoding="utf-8", newline="\n")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", msg)
        shas[tag] = _git(repo, "rev-parse", "HEAD")
    return shas


def run_demo(mode: str = "fast", provider: str | None = None, out_dir: str = "demo_output",
             echo: Callable[[str], None] = print) -> dict:
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    repo = out / "demo_repo"
    overrides = {"llm": {"provider": provider}} if provider else {}
    cfg = load_config(None, overrides)

    echo(f"DocSync live demo · mode={mode}" + (f" · provider={cfg['llm']['provider']}" if mode == "full" else ""))
    shas = build_demo_repo(repo)
    echo(f"Built {repo} with commits " + ", ".join(f"{k}={v[:7]}" for k, v in shas.items()))

    results = {}
    for step, (base, head) in {"step1_refactor": ("C0", "C1"), "step2_breaking": ("C1", "C2")}.items():
        res = run_check(str(repo), shas[base], shas[head], cfg, mode=mode)
        md = generate_markdown_report(res)
        (out / f"{step}.json").write_text(res.model_dump_json(indent=2), encoding="utf-8")
        (out / f"{step}.md").write_text(md, encoding="utf-8")
        drift = sum(1 for it in res.items if it.decision.decision == "DRIFT")
        echo(f"\n== {base} -> {head}: {len(res.changed_symbols)} symbol(s) changed, {len(res.items)} doc section(s) "
             f"checked, {drift} drift, {res.timings.get('total_seconds')} s")
        for it in res.items:
            echo(f"   {it.decision.decision:<9} {it.candidate_doc.file}:{it.candidate_doc.start_line}  "
                 f"{it.decision.reason[:110]}")
        for w in res.warnings:
            echo(f"   note: {w}")
        results[step] = res

    patch = write_or_apply_patch(results["step2_breaking"], str(out / "docsync_fix.patch"), apply=True,
                                 repo_path=str(repo))
    echo(f"\nFix patch: {patch['file']} ({len(patch['files'])} file(s)); applied: {patch['applied']}")
    if patch["applied"]:
        _git(repo, "commit", "-q", "-am", "C3: DocSync documentation fix")
        echo("Committed the fix as C3. `git -C demo_output/demo_repo log --oneline` shows the history.")
    (out / "latest.json").write_text(results["step2_breaking"].model_dump_json(indent=2), encoding="utf-8")
    (out / "latest.md").write_text(generate_markdown_report(results["step2_breaking"]), encoding="utf-8")
    echo(f"Artifacts in {out}")
    return {"results": results, "patch": patch, "repo": str(repo), "out": str(out)}
