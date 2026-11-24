"""
Common interface for every chat model DocSync can call.
Input: a system prompt, a user prompt and whether JSON output is required.
Output: LLMResponse with the text plus the real token counts and latency reported by the provider.
Each model keeps running usage totals and enforces a per-run call cap, so reports never estimate tokens.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass

from docsync.models import LLMUsage


class LLMError(RuntimeError):
    """A provider call failed after its retries (network, quota, bad key, empty reply)."""


class LLMCallLimitError(LLMError):
    """The per-run call cap (llm.max_calls_per_run) was reached."""


class ProviderUnavailableError(LLMError):
    """The requested provider cannot be used (no API key, server not running, model not pulled)."""


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0
    attempts: int = 1


_SECRET_PATTERNS = re.compile(r"AIza[\w-]{20,}|AQ\.[\w-]{10,}|(key=)[^&\s]+")


def redact(text: str) -> str:
    """Remove API-key-like strings from error messages before they reach logs or reports."""
    return _SECRET_PATTERNS.sub(lambda m: (m.group(1) or "") + "[redacted]", str(text))


class ChatModel:
    """Base class: subclasses implement _generate(); this class tracks usage and the call cap."""

    provider = "base"

    def __init__(self, model: str, max_calls: int | None = None) -> None:
        self.model = model
        self.max_calls = max_calls
        self.usage = LLMUsage()
        self._lock = threading.Lock()

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    def generate(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> LLMResponse:
        with self._lock:
            if self.max_calls is not None and self.usage.calls >= self.max_calls:
                raise LLMCallLimitError(f"LLM call cap of {self.max_calls} reached for this run")
            self.usage.calls += 1
        try:
            resp = self._generate(system_prompt, user_prompt, json_mode)
        except LLMError:
            with self._lock:
                self.usage.errors += 1
            raise
        with self._lock:
            self.usage.input_tokens += resp.input_tokens
            self.usage.output_tokens += resp.output_tokens
            self.usage.latency_s = round(self.usage.latency_s + resp.latency_s, 3)
            self.usage.by_model[resp.model] = self.usage.by_model.get(resp.model, 0) + 1
        return resp

    def complete(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        """Text-only convenience wrapper around generate()."""
        return self.generate(system_prompt, user_prompt, json_mode).text

    def _generate(self, system_prompt: str, user_prompt: str, json_mode: bool) -> LLMResponse:
        raise NotImplementedError


# Name used by older code and tests
ChatModelInterface = ChatModel
