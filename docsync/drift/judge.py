"""
LLM drift judge with deterministic guardrails.
Input: ChangedSymbol, candidate DocChunk, numbered evidence and a ChatModel.
Output: (DriftDecision, RepairSuggestion | None).
Guardrails applied in code, not trusted to the model: invalid JSON -> one retry -> MODEL_ERROR; unknown evidence
IDs removed; DRIFT without valid evidence -> UNCERTAIN; provider failures -> MODEL_ERROR (never MATCH);
a repair is requested only for a final DRIFT.
"""

from __future__ import annotations

import json
import re

from docsync.drift.repair import generate_llm_repair
from docsync.llm.base import ChatModel, LLMCallLimitError, LLMError
from docsync.llm.prompts import JUDGE_PROMPTS
from docsync.models import ChangedSymbol, DocChunk, DriftDecision, EvidenceItem, RepairSuggestion
from docsync.rag.evidence import format_evidence_text

_RETRY_NOTE = "\n\nYour previous reply was not valid JSON. Reply with the JSON object only."


def judge_drift(
    changed_symbol: ChangedSymbol,
    doc_chunk: DocChunk,
    evidence: list[EvidenceItem],
    chat_model: ChatModel,
    repo_name: str = "repo",
    prompt_version: str = "V1",
    repair: bool = True,
    repo_path: str | None = None,
    head_sha: str | None = None,
) -> tuple[DriftDecision, RepairSuggestion | None]:
    system, user_tpl = JUDGE_PROMPTS.get(prompt_version.upper(), JUDGE_PROMPTS["V1"])
    user = user_tpl.format(repository=repo_name, symbol=changed_symbol.symbol.name,
                           evidence=format_evidence_text(evidence))
    valid_ids = {item.id for item in evidence}

    decision: DriftDecision | None = None
    for attempt in range(2):
        try:
            raw = chat_model.complete(system, user + (_RETRY_NOTE if attempt else ""), json_mode=True)
        except LLMCallLimitError as exc:
            return _error("UNCERTAIN", f"Not judged: {exc}."), None
        except LLMError as exc:
            return _error("MODEL_ERROR", f"Model call failed: {exc}"), None
        decision = _parse_judge_json(raw, valid_ids)
        if decision.decision != "MODEL_ERROR":
            break

    suggestion = None
    if repair and decision is not None and decision.decision == "DRIFT":
        suggestion = generate_llm_repair(doc_chunk, evidence, decision.reason, chat_model,
                                         evidence_ids=decision.evidence_ids, repo_path=repo_path, head_sha=head_sha)
    return decision, suggestion


def _error(kind: str, reason: str) -> DriftDecision:
    return DriftDecision(decision=kind, confidence=0.0, reason=reason[:400], evidence_ids=[], source="llm")


def _parse_judge_json(raw_text: str, valid_ids: set[str]) -> DriftDecision:
    """Parse the model's JSON and enforce the guardrails."""
    match = re.search(r"\{.*\}", raw_text.strip(), re.S)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        data = None
    if not isinstance(data, dict):
        return DriftDecision(decision="MODEL_ERROR", confidence=0.0, reason="Model returned invalid JSON.",
                             evidence_ids=[], source="llm")

    decision = str(data.get("decision", "UNCERTAIN")).strip().upper()
    if decision not in ("MATCH", "DRIFT", "UNCERTAIN"):
        decision = "UNCERTAIN"
    try:
        confidence = float(data.get("confidence", 0.5))
    except (TypeError, ValueError):
        confidence = 0.5
    if not 0.0 <= confidence <= 1.0:
        return DriftDecision(decision="MODEL_ERROR", confidence=0.0, source="llm", evidence_ids=[],
                             reason=f"Model returned an out-of-range confidence ({confidence}).")

    reason = str(data.get("reason") or "No reason given.")[:600]
    raw_ids = data.get("evidence_ids") or []
    ids = [str(e).strip() for e in raw_ids] if isinstance(raw_ids, list) else []
    evidence_ids = list(dict.fromkeys(e for e in ids if e in valid_ids))
    claims = [c for c in (data.get("claims") or []) if isinstance(c, dict)]
    claims = [{str(k): str(v) for k, v in c.items()} for c in claims]

    if decision == "DRIFT" and not evidence_ids:
        decision = "UNCERTAIN"
        reason += " (Downgraded to UNCERTAIN: no valid evidence cited.)"
    return DriftDecision(decision=decision, confidence=confidence, reason=reason, evidence_ids=evidence_ids,
                         claims=claims, repair_needed=decision == "DRIFT", source="llm")
