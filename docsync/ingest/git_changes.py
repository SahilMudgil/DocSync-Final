"""
Git change detection.
Input: repository path, base SHA and head SHA.
Output: ChangedSymbol list: every Python symbol whose lines changed, with old code/symbol from base,
change type (added/modified/deleted) and contract_changed=False when the AST is identical (comment/format edits).
Git failures raise GitError instead of looking like "no changes".
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from docsync.ingest.code_parser import contract_fingerprint, parse_python_source, to_posix
from docsync.models import ChangedSymbol

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class GitError(RuntimeError):
    """A git command failed (bad SHA, not a repository, git missing)."""


def _git(repo_path: str, args: list[str]) -> str:
    try:
        proc = subprocess.run(
            ["git", *args], cwd=repo_path, capture_output=True, text=True,
            encoding="utf-8", errors="replace", check=False, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitError(f"git {' '.join(args)} could not run: {exc}") from exc
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args)} failed: {proc.stderr.strip()[:300]}")
    return proc.stdout


def _unquote(raw: str) -> str:
    """Diff header path without surrounding quotes (git quotes paths with spaces or special characters)."""
    path = raw.strip()
    if len(path) >= 2 and path[0] == path[-1] == '"':
        path = path[1:-1].encode("latin-1", "backslashreplace").decode("unicode_escape").encode("latin-1").decode(
            "utf-8", "replace")
    return path


def parse_diff_ranges(diff_text: str) -> dict[str, dict[str, list[tuple[int, int]]]]:
    """Map each changed .py file to {'new': ranges in head, 'old': ranges in base, 'status': ...}."""
    files: dict[str, dict] = {}
    old_path = new_path = None
    for line in diff_text.splitlines():
        if line.startswith("--- "):
            old_path = None if line[4:].strip() == "/dev/null" else _unquote(line[4:]).removeprefix("a/")
        elif line.startswith("+++ "):
            new_path = None if line[4:].strip() == "/dev/null" else _unquote(line[4:]).removeprefix("b/")
            path = new_path or old_path
            if path and path.endswith(".py"):
                status = "deleted" if new_path is None else ("added" if old_path is None else "modified")
                files[path] = {"new": [], "old": [], "status": status, "old_path": old_path}
        elif line.startswith("@@"):
            path = new_path or old_path
            match = _HUNK.match(line)
            if not (match and path in files):
                continue
            o_start, o_count = int(match.group(1)), int(match.group(2) or 1)
            n_start, n_count = int(match.group(3)), int(match.group(4) or 1)
            if n_count:
                files[path]["new"].append((n_start, n_start + n_count - 1))
            if o_count:
                files[path]["old"].append((o_start, o_start + o_count - 1))
    return files


def get_git_diff_ranges(repo_path: str, base_sha: str, head_sha: str) -> dict[str, list[tuple[int, int]]]:
    """Changed line ranges in the HEAD version of each .py file (kept for older callers and tests)."""
    diff = _git(repo_path, ["-c", "core.quotepath=off", "diff", "--unified=0", "--no-color", "--find-renames",
                            base_sha, head_sha])
    return {path: info["new"] for path, info in parse_diff_ranges(diff).items()}


def _overlaps(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(max(start, r0) <= min(end, r1) for r0, r1 in ranges)


def _ignored(path: str, ignore_paths: list[str]) -> bool:
    p = to_posix(path)
    return any(p.startswith(ign) or f"/{ign}" in f"/{p}" for ign in ignore_paths)


def get_changed_symbols(
    repo_path: str, base_sha: str, head_sha: str, ignore_paths: list[str] | None = None
) -> list[ChangedSymbol]:
    """All Python symbols touched between base_sha and head_sha."""
    ignore_paths = ignore_paths if ignore_paths is not None else ["tests/", "venv/", ".venv/", ".git/"]
    diff = _git(repo_path, ["-c", "core.quotepath=off", "diff", "--unified=0", "--no-color", "--find-renames",
                            base_sha, head_sha])
    changed: list[ChangedSymbol] = []
    for path, info in parse_diff_ranges(diff).items():
        if _ignored(path, ignore_paths):
            continue
        old_src = _file_at(repo_path, base_sha, info["old_path"]) if info["old_path"] else None
        new_src = _file_at(repo_path, head_sha, path) if info["status"] != "deleted" else None
        old_syms = {s.name: s for s in parse_python_source(old_src or "", path)}
        new_syms = {s.name: s for s in parse_python_source(new_src or "", path)}

        for name, sym in new_syms.items():
            if not _overlaps(sym.start_line, sym.end_line, info["new"]):
                continue
            old = old_syms.get(name)
            fp_old = contract_fingerprint(old.code) if old else None
            fp_new = contract_fingerprint(sym.code)
            # A fingerprint is None when the snippet cannot be parsed alone: then we cannot prove it is cosmetic
            same_ast = fp_old is not None and fp_new is not None and fp_old == fp_new
            changed.append(ChangedSymbol(
                symbol=sym, old_code=old.code if old else None, old_symbol=old,
                change_type="modified" if old else "added", contract_changed=not same_ast,
            ))
        # Symbols that existed in base but are gone in head
        for name, old in old_syms.items():
            touched = info["status"] == "deleted" or _overlaps(old.start_line, old.end_line, info["old"])
            if name not in new_syms and touched:
                changed.append(ChangedSymbol(symbol=old, old_code=old.code, old_symbol=old, change_type="deleted"))
    return changed


def _file_at(repo_path: str, sha: str, rel_path: str) -> str | None:
    try:
        return _git(repo_path, ["show", f"{sha}:{rel_path}"])
    except GitError:
        return None


def file_at_or_disk(repo_path: str, sha: str | None, rel_path: str) -> str | None:
    """File text at a commit, or from the working tree when sha is None (used by repairs)."""
    if sha:
        content = _file_at(repo_path, sha, rel_path)
        if content is not None:
            return content
    path = Path(repo_path) / rel_path
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else None


def snapshot_files(repo_path: str, sha: str, suffixes: tuple[str, ...] = (".py", ".md", ".rst")) -> dict[str, str]:
    """Text of every file with these suffixes as committed at `sha` (one `git archive` call), keyed by POSIX path.
    Checks read code and docs from the commit under review, so uncommitted local edits cannot leak in."""
    import io
    import tarfile

    # No pathspecs: git archive fails outright if any one pattern matches nothing (e.g. a repo without .rst)
    try:
        proc = subprocess.run(["git", "archive", "--format=tar", sha], cwd=repo_path,
                              capture_output=True, check=False, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GitError(f"git archive could not run: {exc}") from exc
    if proc.returncode != 0:
        raise GitError(f"git archive {sha} failed: {proc.stderr.decode(errors='replace').strip()[:300]}")
    files: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(proc.stdout)) as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.endswith(suffixes):
                data = tar.extractfile(member)
                if data is not None:
                    files[member.name] = data.read().decode("utf-8", errors="replace")
    return files


def repo_toplevel(repo_path: str) -> str:
    """Root of the git repository containing repo_path (diff paths are relative to it)."""
    return _git(repo_path, ["rev-parse", "--show-toplevel"]).strip()


def resolve_sha(repo_path: str, ref: str) -> str:
    """Full SHA for a ref (branch, tag, HEAD~1 ...); raises GitError if unknown."""
    return _git(repo_path, ["rev-parse", "--verify", f"{ref}^{{commit}}"]).strip()
