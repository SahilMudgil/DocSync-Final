"""
Documentation repair: turns corrected chunk text into a patch that `git apply` accepts.
Input: the DocChunk, its corrected text (from the rule engine or the LLM), the repository and commit.
Output: RepairSuggestion with a display diff and file_diff, a full-file unified diff computed with difflib.
The model never writes diffs. For .py files only docstring lines may change; anything else is refused.
Suspicious repairs (empty, unchanged, more than twice as long) are flagged needs_review.
"""

from __future__ import annotations

import ast
import difflib
import json
import re

from docsync.ingest.git_changes import file_at_or_disk
from docsync.llm.base import ChatModel, LLMError
from docsync.llm.prompts import REPAIR_SYSTEM, REPAIR_USER
from docsync.models import DocChunk, EvidenceItem, RepairSuggestion
from docsync.rag.evidence import format_evidence_text


def _docstring_lines(source: str, start_line: int) -> tuple[int, int] | None:
    """Line span of the docstring of the def/class that starts at start_line (decorators included)."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            first = min([d.lineno for d in node.decorator_list] + [node.lineno])
            if first == start_line and node.body and isinstance(node.body[0], ast.Expr) \
                    and isinstance(getattr(node.body[0], "value", None), ast.Constant) \
                    and isinstance(node.body[0].value.value, str):
                return node.body[0].lineno, node.body[0].end_lineno or node.body[0].lineno
    return None


def apply_text_edit(file_text: str, chunk: DocChunk, new_text: str) -> str | None:
    """Return file_text with the chunk's text replaced by new_text, or None if it cannot be located safely."""
    lines = file_text.splitlines(keepends=True)
    if chunk.kind == "docstring":
        span = _docstring_lines(file_text, chunk.start_line)
        if span is None:
            return None
        lo, hi = span
    else:
        lo, hi = chunk.start_line, min(chunk.end_line, len(lines))
    region = "".join(lines[lo - 1 : hi])

    if chunk.kind != "docstring" and chunk.text in region:
        new_region = region.replace(chunk.text, new_text.strip("\n"), 1)
        return "".join(lines[: lo - 1]) + new_region + "".join(lines[hi:])

    # Line-by-line replacement (docstrings are dedented by ast.get_docstring, so match on stripped lines)
    old_doc, new_doc = chunk.text.splitlines(), new_text.splitlines()
    region_lines = lines[lo - 1 : hi]
    matcher = difflib.SequenceMatcher(a=old_doc, b=new_doc, autojunk=False)
    cursor = 0  # docstring lines appear in file order, so each match is searched after the previous one
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag != "replace" or (i2 - i1) != (j2 - j1):
            return None  # inserted/removed lines inside a docstring: leave it to a human
        for old_line, new_line in zip(old_doc[i1:i2], new_doc[j1:j2]):
            needle = old_line.strip()
            hits = [k for k in range(cursor, len(region_lines)) if needle and needle in region_lines[k]]
            if not hits:
                return None
            idx = hits[0]
            cursor = idx + 1
            region_lines[idx] = region_lines[idx].replace(old_line.strip(), new_line.strip(), 1)
    return "".join(lines[: lo - 1]) + "".join(region_lines) + "".join(lines[hi:])


def file_unified_diff(path: str, before: str, after: str) -> str:
    diff = difflib.unified_diff(before.splitlines(keepends=True), after.splitlines(keepends=True),
                                fromfile=f"a/{path}", tofile=f"b/{path}", n=3)
    # Every diff line must end with a newline; a source line without one gets git's "no newline" marker
    out = []
    for line in diff:
        out.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(out)


def make_repair(
    chunk: DocChunk,
    new_text: str,
    evidence_ids: list[str],
    notes: str = "",
    repo_path: str | None = None,
    head_sha: str | None = None,
) -> RepairSuggestion:
    """Build a RepairSuggestion with a git-apply-able file diff when the file can be read."""
    new_text = new_text.strip()
    needs_review = (not new_text or new_text == chunk.text.strip() or len(new_text) > 2 * max(1, len(chunk.text)))
    file_diff = ""
    if repo_path and not needs_review:
        original = file_at_or_disk(repo_path, head_sha, chunk.file)
        if original is not None:
            edited = apply_text_edit(original, chunk, new_text)
            if edited is not None and edited != original:
                file_diff = file_unified_diff(chunk.file, original, edited)
            else:
                needs_review = True
                notes = (notes + "; " if notes else "") + "could not map the fix onto the file"
    display = file_diff or "".join(difflib.unified_diff(
        (chunk.text.rstrip("\n") + "\n").splitlines(keepends=True), (new_text + "\n").splitlines(keepends=True),
        fromfile=f"a/{chunk.file}", tofile=f"b/{chunk.file}", n=1))
    return RepairSuggestion(doc_id=chunk.id, new_text=new_text, unified_diff=display.rstrip("\n"),
                            file_diff=file_diff, evidence_ids=evidence_ids, notes=notes, needs_review=needs_review)


def generate_llm_repair(
    doc_chunk: DocChunk,
    evidence: list[EvidenceItem],
    reason: str,
    chat_model: ChatModel,
    evidence_ids: list[str] | None = None,
    repo_path: str | None = None,
    head_sha: str | None = None,
) -> RepairSuggestion | None:
    """Ask the model for corrected chunk text; return None if it gives no usable text."""
    user = REPAIR_USER.format(doc_text=doc_chunk.text,
                              evidence_and_reason=f"{format_evidence_text(evidence)}\n\nJudge reason: {reason}")
    try:
        raw = chat_model.complete(REPAIR_SYSTEM, user, json_mode=True)
    except LLMError:
        return None
    match = re.search(r"\{.*\}", raw, re.S)
    try:
        data = json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:
        data = {}
    new_text = str(data.get("new_text") or "").strip()
    if not new_text:
        return None
    valid = {e.id for e in evidence}
    cited = [e for e in data.get("evidence_ids", []) if e in valid] or list(evidence_ids or [])
    return make_repair(doc_chunk, new_text, cited, str(data.get("notes", ""))[:300], repo_path, head_sha)
