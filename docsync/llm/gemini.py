"""
Google Gemini client over the REST API (generativelanguage.googleapis.com, v1beta).
Input: prompts; API keys from GEMINI_API_KEY, GEMINI_API_KEY_2 ... GEMINI_API_KEY_9 and GOOGLE_API_KEY.
Output: LLMResponse with real token counts from usageMetadata.
Keys are rotated: a rate-limited key rests (exponential back-off) while the next one serves; a rejected key is
switched off for the rest of the process. Keys travel in the x-goog-api-key header, never in the URL.
"""

from __future__ import annotations

import os
import queue
import random
import threading
import time

import requests

from docsync.config import load_env_file
from docsync.llm.base import ChatModel, LLMError, LLMResponse, ProviderUnavailableError, redact

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
RATE_LIMITED = {429}
TRANSIENT = {500, 502, 503, 504}
KEY_REJECTED = {400, 401, 403}  # 400 is only treated as a key problem when the body says so


def gemini_keys_from_env() -> list[str]:
    """All configured Gemini keys, de-duplicated, in a stable order."""
    load_env_file()
    names = ["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 10)] + ["GOOGLE_API_KEY"]
    keys: list[str] = []
    for name in names:
        value = (os.getenv(name) or "").strip()
        if value and value not in keys and not value.startswith("your_"):
            keys.append(value)
    return keys


class _KeySlot:
    def __init__(self, key: str) -> None:
        self.key = key
        self.rest_until = 0.0
        self.strikes = 0
        self.disabled = False


class KeyPool:
    """Thread-safe round-robin over API keys with per-key cool-down."""

    def __init__(self, keys: list[str]) -> None:
        if not keys:
            raise ProviderUnavailableError(
                "No Gemini API key found. Set GEMINI_API_KEY (and optionally GEMINI_API_KEY_2..9) in .env."
            )
        self.slots = [_KeySlot(k) for k in keys]
        self._next = 0
        self._lock = threading.Lock()

    def acquire(self) -> tuple[int, _KeySlot, float]:
        """Return (index, slot, seconds to wait) for the best available key."""
        with self._lock:
            live = [(i, s) for i, s in enumerate(self.slots) if not s.disabled]
            if not live:
                raise ProviderUnavailableError("Every Gemini API key was rejected (invalid or no access).")
            now = time.monotonic()
            # Start from the round-robin pointer so load spreads evenly across keys
            ordered = sorted(live, key=lambda p: ((p[0] - self._next) % len(self.slots)))
            ready = [(i, s) for i, s in ordered if s.rest_until <= now]
            i, slot = ready[0] if ready else min(ordered, key=lambda p: p[1].rest_until)
            self._next = (i + 1) % len(self.slots)
            return i, slot, max(0.0, slot.rest_until - now)

    def rest(self, slot: _KeySlot, base_s: float = 4.0) -> None:
        with self._lock:
            slot.strikes += 1
            slot.rest_until = time.monotonic() + min(60.0, base_s * (2 ** (slot.strikes - 1)))

    def ok(self, slot: _KeySlot) -> None:
        with self._lock:
            slot.strikes = 0

    def disable(self, slot: _KeySlot) -> None:
        with self._lock:
            slot.disabled = True

    def status(self) -> list[dict]:
        """Per-key state for the dashboard. Never includes the key itself."""
        now = time.monotonic()
        return [
            {"slot": i + 1, "disabled": s.disabled, "resting_s": round(max(0.0, s.rest_until - now), 1)}
            for i, s in enumerate(self.slots)
        ]


# Model health shared by all clients: overloaded (HTTP 503) models rest briefly, retired ones (404) are skipped
_MODEL_REST_UNTIL: dict[str, float] = {}
_MODEL_GONE: set[str] = set()
_MODEL_LOCK = threading.Lock()
MODEL_REST_S = 30.0

# One pool per process so key health is shared by every client (CLI run, dashboard sessions)
_POOL: KeyPool | None = None
_POOL_LOCK = threading.Lock()


def get_key_pool() -> KeyPool:
    global _POOL
    with _POOL_LOCK:
        keys = gemini_keys_from_env()
        if _POOL is None or [s.key for s in _POOL.slots] != keys:
            _POOL = KeyPool(keys)
        return _POOL


class GeminiChatModel(ChatModel):
    provider = "gemini"

    def __init__(
        self,
        model: str,
        temperature: float = 0.0,
        timeout_s: float = 60,
        max_output_tokens: int = 768,
        max_calls: int | None = None,
        thinking_level: str | None = "minimal",
        pool: KeyPool | None = None,
        session: requests.Session | None = None,
        fallback_models: list[str] | None = None,
    ) -> None:
        super().__init__(model, max_calls)
        self.models = [model] + [m for m in (fallback_models or []) if m and m != model]
        self.pool = pool or get_key_pool()
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_output_tokens = max_output_tokens
        self.thinking_level = thinking_level
        self.session = session or requests.Session()
        self.max_attempts = min(8, 2 * len(self.pool.slots) + 1)
        self.attempt_timeout_s = min(30.0, float(timeout_s))  # read timeout of one HTTP attempt
        self.hedge_after_s = 6.0  # p95 of a normal call is ~2 s; beyond 6 s the call is likely stalled

    def _pick_model(self) -> str:
        """Primary model unless it is resting after a 503; then the first healthy fallback."""
        now = time.monotonic()
        with _MODEL_LOCK:
            alive = [m for m in self.models if m not in _MODEL_GONE] or [self.model]
            for m in alive:
                if _MODEL_REST_UNTIL.get(m, 0.0) <= now:
                    return m
            return min(alive, key=lambda m: _MODEL_REST_UNTIL.get(m, 0.0))

    def _payload(self, system_prompt: str, user_prompt: str, json_mode: bool, model: str | None = None) -> dict:
        gen: dict = {"temperature": self.temperature, "maxOutputTokens": self.max_output_tokens}
        if json_mode:
            gen["responseMimeType"] = "application/json"
        if self.thinking_level and (model or self.model).startswith("gemini-3"):
            gen["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        payload: dict = {"contents": [{"role": "user", "parts": [{"text": user_prompt}]}], "generationConfig": gen}
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        return payload

    def _attempt(self, model: str, payload: dict, slot: _KeySlot) -> tuple[str, object, float]:
        """One HTTP call. Returns (outcome, data-or-error, seconds); outcome is ok | retry | fatal."""
        url = f"{API_ROOT}/{model}:generateContent"
        start = time.perf_counter()
        try:
            resp = self.session.post(url, json=payload, timeout=(5, self.attempt_timeout_s),
                                     headers={"x-goog-api-key": slot.key, "Content-Type": "application/json"})
        except requests.RequestException as exc:
            return "retry", f"network error: {redact(exc)}", time.perf_counter() - start
        elapsed = time.perf_counter() - start
        if resp.status_code == 200:
            try:
                data = resp.json()
            except ValueError:  # truncated or proxy-mangled body: try again on another attempt
                return "retry", "HTTP 200 with a body that is not JSON", elapsed
            self.pool.ok(slot)
            return "ok", (model, data), elapsed
        body = redact(resp.text[:300])
        err = f"HTTP {resp.status_code}: {body}"
        if resp.status_code in RATE_LIMITED:
            self.pool.rest(slot)
            return "retry", err, elapsed
        if resp.status_code in KEY_REJECTED and ("API key" in body or "API_KEY" in body or resp.status_code != 400):
            self.pool.disable(slot)
            return "retry", err, elapsed
        if resp.status_code == 404:
            if len(self.models) == 1:
                return "fatal", ProviderUnavailableError(f"Gemini model '{model}' not found: {body}"), elapsed
            with _MODEL_LOCK:
                _MODEL_GONE.add(model)
            return "retry", err, elapsed
        if resp.status_code in TRANSIENT:
            if resp.status_code == 503 and len(self.models) > 1:
                with _MODEL_LOCK:
                    _MODEL_REST_UNTIL[model] = time.monotonic() + MODEL_REST_S
            return "retry", err, elapsed
        return "fatal", LLMError(f"Gemini request rejected: {err}"), elapsed

    def _generate(self, system_prompt: str, user_prompt: str, json_mode: bool) -> LLMResponse:
        """Hedged call: if a key has not answered within hedge_after_s, the same request goes to the next key
        in parallel and the first good answer wins. Removes the rare 60 s server stalls from live runs.
        Attempts run on daemon threads, so a stalled loser never keeps the process alive after we return."""
        deadline = time.monotonic() + self.timeout_s
        results: queue.Queue = queue.Queue()
        state = {"attempts": 0, "in_flight": 0}
        last_error = "no attempt made"

        def launch(hedge: bool) -> None:
            _, slot, wait = self.pool.acquire()
            if wait > 0:
                if hedge:
                    return  # only hedge with a key that is ready now
                time.sleep(min(wait, max(0.0, deadline - time.monotonic())) + random.random() * 0.2)
            model = self._pick_model()
            payload = self._payload(system_prompt, user_prompt, json_mode, model)
            state["attempts"] += 1
            state["in_flight"] += 1
            def run() -> None:
                try:
                    results.put(self._attempt(model, payload, slot))
                except Exception as exc:  # any surprise must still answer, or the caller waits for the deadline
                    results.put(("retry", f"attempt failed: {redact(exc)}", 0.0))

            threading.Thread(target=run, daemon=True, name="gemini-attempt").start()

        while time.monotonic() < deadline:
            if state["in_flight"] == 0:
                if state["attempts"] >= self.max_attempts:
                    break
                launch(hedge=False)
            wait_s = min(self.hedge_after_s, max(0.05, deadline - time.monotonic()))
            try:
                outcome, data, elapsed = results.get(timeout=wait_s)
            except queue.Empty:
                if state["in_flight"] < 2 and state["attempts"] < self.max_attempts:
                    launch(hedge=True)
                continue
            state["in_flight"] -= 1
            if outcome == "ok":
                return self._parse(*data, elapsed, state["attempts"])
            if outcome == "fatal":
                raise data  # type: ignore[misc]
            last_error = str(data)
        raise LLMError(f"Gemini call failed after {state['attempts']} attempt(s): {last_error}")

    def _parse(self, model: str, data: dict, elapsed: float, attempt: int) -> LLMResponse:
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates returned")
            raise LLMError(f"Gemini returned no answer ({reason})")
        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if not text:
            raise LLMError(f"Gemini returned an empty answer (finishReason={cand.get('finishReason')})")
        usage = data.get("usageMetadata") or {}
        out_tokens = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))
        return LLMResponse(
            text=text,
            model=model,
            input_tokens=int(usage.get("promptTokenCount", 0)),
            output_tokens=out_tokens,
            latency_s=round(elapsed, 3),
            attempts=attempt,
        )
