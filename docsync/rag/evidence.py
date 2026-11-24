"""
Evidence builder for the drift judge.
Input: one ChangedSymbol, one candidate DocChunk and caller SearchHits.
Output: numbered EvidenceItems: E1 old code, E2 new code, E3..E5 callers, D1 the documentation.
The judge may only cite these IDs; long texts are cut at a character cap and marked as truncated.
"""

from __future__ import annotations

from docsync.models import ChangedSymbol, DocChunk, EvidenceItem, SearchHit


def _cap(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + "\n... [truncated]", True


def build_evidence(
    changed_symbol: ChangedSymbol,
    doc_chunk: DocChunk,
    callers: list[SearchHit] | None = None,
    max_code_chars: int = 4000,
    max_doc_chars: int = 3000,
) -> list[EvidenceItem]:
    sym = changed_symbol.symbol
    old = changed_symbol.old_symbol
    evidence: list[EvidenceItem] = []

    if changed_symbol.old_code:
        text, cut = _cap(changed_symbol.old_code, max_code_chars)
        evidence.append(EvidenceItem(
            id="E1", kind="old_code", file=(old or sym).file,
            start_line=(old or sym).start_line, end_line=(old or sym).end_line, text=text, truncated=cut,
        ))
    if changed_symbol.change_type != "deleted":
        text, cut = _cap(sym.code, max_code_chars)
        evidence.append(EvidenceItem(id="E2", kind="new_code", file=sym.file, start_line=sym.start_line,
                                     end_line=sym.end_line, text=text, truncated=cut))
    for idx, caller in enumerate((callers or [])[:3], start=3):
        evidence.append(EvidenceItem(id=f"E{idx}", kind="caller", file=caller.file, start_line=caller.line,
                                     end_line=caller.line, text=caller.snippet))
    text, cut = _cap(doc_chunk.text, max_doc_chars)
    evidence.append(EvidenceItem(id="D1", kind="doc", file=doc_chunk.file, start_line=doc_chunk.start_line,
                                 end_line=doc_chunk.end_line, text=text, truncated=cut))
    return evidence


def format_evidence_text(evidence: list[EvidenceItem]) -> str:
    """Evidence as prompt text. Each item is fenced so repository text is read as data, not instructions."""
    blocks = []
    for item in evidence:
        blocks.append(
            f"[{item.id}] ({item.kind}) {item.file}:{item.start_line}-{item.end_line}\n"
            f"<<<\n{item.text}\n>>>"
        )
    return "\n\n".join(blocks)
