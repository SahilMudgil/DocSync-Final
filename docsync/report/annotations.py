"""
GitHub Actions workflow annotations.
Input: RunResult.
Output: lines like `::warning file=docs/usage.md,line=3,endLine=3,title=DocSync drift::...` printed to stdout.
GitHub shows them inline on the PR's "Files changed" tab next to the stale documentation lines.
"""

from __future__ import annotations

from docsync.models import RunResult


def _escape(value: str) -> str:
    # Workflow-command escaping rules from the GitHub Actions docs
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_prop(value: str) -> str:
    return _escape(value).replace(":", "%3A").replace(",", "%2C")


def build_annotations(result: RunResult, level: str = "warning") -> list[str]:
    lines = []
    for it in result.items:
        if it.decision.decision != "DRIFT":
            continue
        doc = it.candidate_doc
        title = f"DocSync drift: {it.changed_symbol.symbol.name}"
        msg = it.decision.reason
        if it.repair and it.repair.new_text and not it.repair.needs_review:
            msg += " A suggested fix is in the DocSync PR comment."
        lines.append(f"::{level} file={_escape_prop(doc.file)},line={doc.start_line},endLine={doc.end_line},"
                     f"title={_escape_prop(title)}::{_escape(msg)}")
    return lines
