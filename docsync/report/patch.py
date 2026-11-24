"""
Patch export and application for proposed documentation repairs.
Input: RunResult.
Output: one patch file combining every repair's file_diff (real `git apply` format), optionally applied.
Safety: only .md/.rst/.txt files, or Python files whose changed lines are inside docstrings (guaranteed by
drift/repair.py), can be patched; `git apply --check` runs first and nothing is applied if it fails.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

from docsync.models import RunResult

DOC_SUFFIXES = (".md", ".rst", ".txt")


def _repairs(result: RunResult) -> list:
    return [it for it in result.items
            if it.decision.decision == "DRIFT" and it.repair and not it.repair.needs_review]


def extract_unified_patches(result: RunResult, repo_path: str | None = None) -> str:
    """One patch with a single diff per file. With repo_path, all fixes to a file are applied to one copy of it
    (bottom-up, so line numbers stay valid) and diffed once; separate per-repair diffs of the same file would
    conflict when their context lines overlap. Without repo_path, the stored per-repair diffs are joined."""
    items = _repairs(result)
    if repo_path:
        from docsync.drift.repair import apply_text_edit, file_unified_diff
        from docsync.ingest.git_changes import file_at_or_disk

        sha = result.head if result.kind == "check" and result.head not in ("", "WORKTREE") else None
        by_file: dict[str, list] = {}
        for it in items:
            by_file.setdefault(it.candidate_doc.file, []).append(it)
        patches: list[str] = []
        for path in sorted(by_file):
            original = file_at_or_disk(repo_path, sha, path)
            if original is None:  # file not readable here: fall back to the diffs stored with each repair
                patches.append(_stored_diffs(by_file[path]))
                continue
            edited, seen = original, set()
            for it in sorted(by_file[path], key=lambda i: i.candidate_doc.start_line, reverse=True):
                key = (it.candidate_doc.id, it.repair.new_text)
                if key in seen:
                    continue
                seen.add(key)
                updated = apply_text_edit(edited, it.candidate_doc, it.repair.new_text)
                if updated is not None:  # a fix that no longer maps (overlapping edit) is left out, not forced
                    edited = updated
            if edited != original:
                patches.append(file_unified_diff(path, original, edited))
        return "".join(patches)

    return _stored_diffs(items)


def _stored_diffs(items: list) -> str:
    seen: set[str] = set()
    patches = []
    for it in items:
        # Results saved by older versions only have unified_diff; use it when it is a file-level patch
        diff = it.repair.file_diff or (it.repair.unified_diff if it.repair.unified_diff.startswith("--- a/") else "")
        if diff and diff not in seen:
            seen.add(diff)
            patches.append(diff if diff.endswith("\n") else diff + "\n")
    return "".join(patches)


def print_suggested_diffs(result: RunResult) -> None:
    items = [it for it in result.items if it.decision.decision == "DRIFT" and it.repair]
    if not items:
        sys.stdout.write("[DocSync] No repair suggestions.\n")
        return
    for n, it in enumerate(items, 1):
        flag = " (needs review)" if it.repair.needs_review else ""
        sys.stdout.write(f"--- Suggestion {n}: {it.candidate_doc.file} (from {it.changed_symbol.symbol.name}){flag}\n")
        sys.stdout.write((it.repair.unified_diff or "(no diff)") + "\n\n")


def _targets(patch_text: str) -> list[str]:
    return [line[6:].strip() for line in patch_text.splitlines() if line.startswith("+++ b/")]


def _allowed(result: RunResult, target: str) -> bool:
    if target.endswith(DOC_SUFFIXES):
        return True
    # Python files only for docstring repairs (their diffs are restricted to docstring lines)
    return target.endswith(".py") and all(
        it.candidate_doc.kind == "docstring" for it in result.items
        if it.repair and (it.repair.file_diff or it.repair.unified_diff) and it.candidate_doc.file == target
    )


def write_or_apply_patch(result: RunResult, out_file: str, apply: bool = False, repo_path: str = ".") -> dict[str, Any]:
    patch_text = extract_unified_patches(result, repo_path=repo_path)
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(patch_text, encoding="utf-8", newline="\n")
    status: dict[str, Any] = {"file": str(out), "bytes": len(patch_text.encode()), "files": _targets(patch_text),
                              "applied": False}
    if not patch_text:
        sys.stdout.write(f"[DocSync] No applicable repairs; wrote empty patch {out}\n")
        return status
    sys.stdout.write(f"[DocSync] Wrote patch for {len(status['files'])} file(s) to {out}\n")
    if not apply:
        return status

    blocked = [t for t in status["files"] if not _allowed(result, t)]
    if blocked:
        status["error"] = f"Security guard: refusing to patch non-documentation files: {', '.join(blocked)}"
        sys.stderr.write(f"[DocSync] {status['error']}\n")
        return status
    for args in (["apply", "--check"], ["apply"]):
        proc = subprocess.run(["git", *args, str(out.resolve())], cwd=repo_path, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", check=False)
        if proc.returncode != 0:
            status["error"] = proc.stderr.strip()[:500]
            sys.stderr.write(f"[DocSync] git {' '.join(args)} failed: {status['error']}\n")
            return status
    status["applied"] = True
    sys.stdout.write(f"[DocSync] Applied {out} to {repo_path}\n")
    return status
