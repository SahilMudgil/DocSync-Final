"""
Ollama client for open-weights code models (default qwen2.5-coder:3b on the local GPU).
Input: prompts; server address from OLLAMA_BASE_URL (default http://127.0.0.1:11434; on Windows "localhost"
tries IPv6 first and adds ~2 s per call because Ollama listens on IPv4).
Output: LLMResponse with real token counts (prompt_eval_count / eval_count) and latency.
JSON mode uses Ollama's `format: "json"`, which constrains decoding so small models still return valid JSON.
"""

from __future__ import annotations

import os
import time

import requests

from docsync.llm.base import ChatModel, LLMError, LLMResponse, ProviderUnavailableError, redact

DEFAULT_URL = "http://127.0.0.1:11434"


def ollama_base_url() -> str:
    return (os.getenv("OLLAMA_BASE_URL") or DEFAULT_URL).rstrip("/")


def ollama_status(base_url: str | None = None, timeout_s: float = 2.0) -> dict:
    """Reachability and installed models, for the dashboard and `docsync doctor`."""
    url = (base_url or ollama_base_url()).rstrip("/")
    try:
        resp = requests.get(f"{url}/api/tags", timeout=timeout_s)
        resp.raise_for_status()
        models = sorted(m.get("name", "") for m in resp.json().get("models", []))
        return {"reachable": True, "url": url, "models": models}
    except (requests.RequestException, ValueError) as exc:
        return {"reachable": False, "url": url, "models": [], "error": redact(exc)[:160]}


class OllamaChatModel(ChatModel):
    provider = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        temperature: float = 0.0,
        timeout_s: float = 120,
        max_output_tokens: int = 768,
        num_ctx: int = 4096,
        max_calls: int | None = None,
        session: requests.Session | None = None,
    ) -> None:
        super().__init__(model, max_calls)
        self.base_url = (base_url or ollama_base_url()).rstrip("/")
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_output_tokens = max_output_tokens
        self.num_ctx = num_ctx
        self.session = session or requests.Session()

    def _generate(self, system_prompt: str, user_prompt: str, json_mode: bool) -> LLMResponse:
        payload: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens,
                "num_ctx": self.num_ctx,
                "seed": 42,
            },
        }
        if json_mode:
            payload["format"] = "json"
        start = time.perf_counter()
        try:
            resp = self.session.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout_s)
        except requests.ConnectionError as exc:
            raise ProviderUnavailableError(
                f"Ollama is not running at {self.base_url}. Start it with start.ps1 or `ollama serve`."
            ) from exc
        except requests.RequestException as exc:
            raise LLMError(f"Ollama request failed: {redact(exc)}") from exc
        elapsed = time.perf_counter() - start

        if resp.status_code == 404:
            raise ProviderUnavailableError(
                f"Ollama model '{self.model}' is not pulled. Run: ollama pull {self.model}"
            )
        if resp.status_code != 200:
            raise LLMError(f"Ollama HTTP {resp.status_code}: {resp.text[:200]}")
        data = resp.json()
        text = ((data.get("message") or {}).get("content") or "").strip()
        if not text:
            raise LLMError("Ollama returned an empty answer")
        return LLMResponse(
            text=text,
            model=self.model,
            input_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
            latency_s=round(elapsed, 3),
        )
