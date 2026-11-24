"""
Markdown report for PR comments, the CLI and saved artifacts.
Input: RunResult.
Output: Markdown: a header naming the provider/model/retrieval that really ran, a summary table, one section per
drift with evidence, reason and suggested patch, then warnings. Table cells are escaped and the whole report is
kept under GitHub's comment size limit.
"""

from __future__ import annotations

from docsync.models import DriftItemResult, RunResult

GITHUB_COMMENT_LIMIT = 60000
_ICON = {"DRIFT": "🔴 DRIFT", "MATCH": "🟢 MATCH", "UNCERTAIN": "🟡 UNCERTAIN", "MODEL_ERROR": "⚫ MODEL_ERROR"}


def _cell(text: str, limit: int = 120) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _sym_label(it: DriftItemResult) -> str:
    sym = it.changed_symbol.symbol
    return f"`{sym.name}()`" if sym.kind != "class" else f"`{sym.name}`"


def _header(result: RunResult) -> list[str]:
    counts = {k: sum(1 for it in result.items if it.decision.decision == k)
              for k in ("DRIFT", "MATCH", "UNCERTAIN", "MODEL_ERROR")}
    engine = ("rule engine (no LLM)" if result.provider == "rules"
              else f"{result.provider} · `{result.model}`")
    scope = (f"`{result.base[:7]}` → `{result.head[:7]}`" if result.kind == "check" else "whole working tree")
    tok = result.token_usage or {}
    lines = [
        "## DocSync documentation check" if result.kind == "check" else "## DocSync documentation health scan",
        "",
        f"**Scope:** {scope} · **Mode:** `{result.mode}` · **Judge:** {engine}",
        f"**Retrieval:** {result.retrieval_mode} · "
        f"**Sourcegraph:** {'used' if result.sourcegraph_used else 'not used (local search)'}",
        "",
        f"**Symbols changed:** {_symbol_count(result)}"
        f" · **Doc sections checked:** {len(result.items)} · "
        + " · ".join(f"**{k}:** {v}" for k, v in counts.items() if v or k in ("DRIFT", "MATCH")),
    ]
    if tok.get("llm_calls"):
        lines.append(f"**LLM calls:** {tok['llm_calls']} · **tokens:** {tok.get('input_tokens', 0)} in / "
                     f"{tok.get('output_tokens', 0)} out · **time:** {result.timings.get('total_seconds', 0)} s")
    else:
        lines.append(f"**Time:** {result.timings.get('total_seconds', 0)} s")
    return lines


def code_fence(text: str) -> str:
    """A backtick fence longer than any backtick run in text, so a diff of Markdown cannot close it early."""
    import re

    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def generate_markdown_report(result: RunResult, max_chars: int = GITHUB_COMMENT_LIMIT) -> str:
    lines = _header(result)
    if not result.items:
        lines += ["", "No documented contract changes found. Nothing to review."]
    else:
        lines += ["", "| Symbol | Documentation | Decision | Confidence | Evidence |", "|---|---|---|---:|---|"]
        for it in result.items:
            doc = it.candidate_doc
            lines.append(f"| {_sym_label(it)} | `{_cell(doc.file, 60)}:{doc.start_line}-{doc.end_line}` | "
                         f"{_ICON[it.decision.decision]} | {it.decision.confidence:.2f} | "
                         f"{_cell(', '.join(it.decision.evidence_ids) or '-')} |")

    drifts = [it for it in result.items if it.decision.decision == "DRIFT"]
    for n, it in enumerate(drifts, 1):
        doc, sym = it.candidate_doc, it.changed_symbol.symbol
        lines += ["", f"### {n}. `{doc.file}` lines {doc.start_line}-{doc.end_line}",
                  f"- **Caused by:** `{sym.name}` in `{sym.file}:{sym.start_line}` ({it.changed_symbol.change_type})",
                  f"- **Why:** {_cell(it.decision.reason, 500)}",
                  f"- **Evidence:** {', '.join(f'`{e}`' for e in it.decision.evidence_ids)} · decided by "
                  f"{'rules' if it.decision.source == 'rules' else 'LLM'}"]
        if it.retrieval_ranks:
            lines.append("- **Retrieved by:** " + ", ".join(f"{k} #{v}" for k, v in sorted(it.retrieval_ranks.items())))
        if it.repair and it.repair.unified_diff:
            label = "Suggested fix" + (" (needs review)" if it.repair.needs_review else "")
            fence = code_fence(it.repair.unified_diff)
            lines += ["", f"<details open><summary>{label}</summary>", "", f"{fence}diff", it.repair.unified_diff,
                      fence,
                      "", "</details>"]
        for ec in it.example_checks:
            if ec.status != "PASS":
                lines.append(f"- **Example block {ec.block_index}:** {ec.status} — {_cell('; '.join(ec.details), 300)}")

    if result.warnings:
        lines += ["", "<details><summary>Notes</summary>", ""] + [f"- {_cell(w, 300)}" for w in result.warnings] + \
                 ["", "</details>"]
    lines += ["", "---", "_DocSync proposes; a human decides. Nothing is changed or merged automatically._"]

    text = "\n".join(lines)
    if len(text) > max_chars:
        cut = text[: max_chars - 200].rsplit("\n", 1)[0]
        text = cut + "\n\n… report truncated to fit GitHub's comment limit; the full report is in the run artifact."
    return text


def _symbol_count(result: RunResult) -> int:
    return len(result.changed_symbols) or len({it.changed_symbol.symbol.name for it in result.items})
