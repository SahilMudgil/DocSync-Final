"""
Scripted chat model for offline tests ONLY. It is not an AI model and its output is never a result.
Input: the same prompts the real models get.
Output: deterministic replies built from simple, visible rules (below), so pipeline plumbing can be tested
without network or keys. Any run that uses it is labelled provider "fake" and evaluation marks it smoke_test.
"""

from __future__ import annotations

import json
import re

from docsync.llm.base import ChatModel, LLMResponse

_DEFAULT_IN_CODE = re.compile(r"\b([A-Za-z_]\w*)\s*(?::\s*[^=,)\n]+)?=\s*([\w.\-'\"]+)")
_DEFAULT_IN_DOC = re.compile(r"\b([A-Za-z_]\w*)\b[^.\n]{0,40}?defaults?\s+to\s+(?:a\s+|an\s+)?([\w.\-'\"]+)", re.I)


def _evidence_block(prompt: str, eid: str) -> str:
    match = re.search(rf"\[{eid}\][^\n]*\n(.*?)(?=\n\[[ED]\d+\]|\Z)", prompt, re.S)
    return match.group(1) if match else ""


def _scripted_judgement(prompt: str) -> tuple[str, str]:
    """DRIFT when a `name ... defaults to X` claim in D1 disagrees with `name=Y` in the new code E2."""
    code = _evidence_block(prompt, "E2")
    doc = _evidence_block(prompt, "D1")
    code_defaults = {n.lower(): v.strip("'\"") for n, v in _DEFAULT_IN_CODE.findall(code)}
    for name, doc_value in _DEFAULT_IN_DOC.findall(doc):
        new = code_defaults.get(name.lower())
        if new is not None and new != doc_value.strip("'\"").rstrip("."):
            return "DRIFT", f"D1 says {name} defaults to {doc_value}; E2 sets {name}={new}."
    return "MATCH", "No default stated in D1 contradicts E2."


class FakeChatModel(ChatModel):
    provider = "fake"

    def __init__(self, model: str = "scripted", max_calls: int | None = None) -> None:
        super().__init__(model, max_calls)

    def _generate(self, system_prompt: str, user_prompt: str, json_mode: bool) -> LLMResponse:
        text = self._reply(system_prompt, user_prompt)
        # Token counts are character-based estimates; the fake model is never used for reported numbers
        return LLMResponse(text=text, model=self.model, input_tokens=len(user_prompt) // 4,
                           output_tokens=len(text) // 4, latency_s=0.0)

    def _reply(self, system: str, user: str) -> str:
        if "structured Google-style" in system:
            params = re.findall(r"def \w+\(([^)]*)\)", user)
            names = [p.split(":")[0].split("=")[0].strip() for p in (params[0].split(",") if params else [])]
            args = "\n".join(f"    {n}: Description." for n in names if n and n != "self")
            tail = "Returns:\n    Result value.\nRaises:\n    ValueError: On bad input.\n"
            return f'"""Summary.\n\nArgs:\n{args}\n{tail}"""'
        if "concise, accurate docstring" in system:
            return '"""Summary of what the function does."""'
        if "refactoring tool" in system:
            header = next((ln for ln in user.splitlines() if ln.strip().startswith("def ")), "def refactored():")
            return f"{header.strip()}\n    return None\n"
        if "explain software code" in system:
            return "1. Purpose: summary.\n2. Inputs: parameters.\n3. Output: return value."
        if "test engineer writing pytest" in system:
            mod = re.search(r"Target Module Import Path:\s*(\S+)", user)
            fn = re.search(r"-\s*([A-Za-z_]\w*)\(", user)
            mod_name = mod.group(1) if mod else "sample_module"
            fn_name = fn.group(1) if fn else "target_fn"
            return (
                f"import pytest\n"
                f"import {mod_name}\n\n\n"
                f"def test_{fn_name}_exists():\n"
                f"    assert hasattr({mod_name}, '{fn_name}')\n"
            )
        if "Retrieved Repository Context:" in user:
            loc = re.search(r"\[[^\]]+\]\s*\(([^)]+)\)", user)
            return f"Scripted answer (test model). Most relevant source: {loc.group(1) if loc else 'none'}."
        if "new_text" in user:  # repair prompt
            doc = user.split("Current Documentation:", 1)[-1].split("Evidence and Judge Reason:", 1)[0].strip()
            return json.dumps({"new_text": doc, "evidence_ids": ["E2", "D1"], "notes": "scripted: no change"})
        decision, reason = _scripted_judgement(user)
        reply = {"decision": decision, "confidence": 0.9, "reason": reason, "evidence_ids": ["E2", "D1"]}
        if "claim-by-claim" in system:
            status = "CONTRADICTED" if decision == "DRIFT" else "SUPPORTED"
            reply["claims"] = [{"claim": "documented default values", "status": status}]
        return json.dumps(reply)
