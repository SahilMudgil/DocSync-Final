"""
Model factory: the one place that turns a provider name into a chat model.
Input: provider ("gemini" | "ollama" | "fake"), optional model name, optional config dict.
Output: a ChatModel. There is NO silent fallback: an unavailable provider raises ProviderUnavailableError,
so a report can never claim one model while another one answered.
"""

from __future__ import annotations

from typing import Any

from docsync.config import DEFAULTS, model_for, normalize_config
from docsync.llm.base import (  # noqa: F401  (re-exported for callers)
    ChatModel,
    ChatModelInterface,
    LLMCallLimitError,
    LLMError,
    LLMResponse,
    ProviderUnavailableError,
)
from docsync.llm.fake import FakeChatModel
from docsync.llm.gemini import GeminiChatModel, gemini_keys_from_env, get_key_pool
from docsync.llm.ollama import OllamaChatModel, ollama_status

PROVIDERS = ("gemini", "ollama", "fake")


def get_chat_model(
    provider: str | None = None,
    model: str | None = None,
    cfg: dict[str, Any] | None = None,
    max_calls: int | None = None,
) -> ChatModel:
    """Build the chat model for a provider. Model name defaults to the configured one for that provider."""
    conf = normalize_config(cfg)
    llm = conf["llm"]
    prov = (provider or llm.get("provider") or "gemini").lower()
    if prov not in PROVIDERS:
        raise ProviderUnavailableError(f"Unknown LLM provider '{prov}'. Choose one of: {', '.join(PROVIDERS)}")
    name = model or model_for(conf, prov)
    common = {
        "temperature": float(llm.get("temperature", 0.0)),
        "max_output_tokens": int(llm.get("max_output_tokens", 768)),
        "max_calls": max_calls,
    }
    if prov == "gemini":
        fallbacks = [] if model else list(llm.get("fallback_models", {}).get("gemini", []))
        return GeminiChatModel(name, timeout_s=float(llm.get("timeout_s", 60)), fallback_models=fallbacks, **common)
    if prov == "ollama":
        return OllamaChatModel(name, timeout_s=max(120.0, float(llm.get("timeout_s", 60))), **common)
    return FakeChatModel(name if model else DEFAULTS["llm"]["models"]["fake"], max_calls=max_calls)


def provider_status(cfg: dict[str, Any] | None = None) -> dict[str, dict]:
    """What can run right now, for the dashboard header and `docsync doctor`. Never includes key values."""
    conf = normalize_config(cfg)
    keys = gemini_keys_from_env()
    gemini: dict = {"model": model_for(conf, "gemini"), "keys": len(keys), "available": bool(keys)}
    if keys:
        gemini["key_slots"] = get_key_pool().status()
    oll = ollama_status()
    wanted = model_for(conf, "ollama")
    oll.update({"model": wanted, "available": oll["reachable"] and wanted in oll["models"]})
    return {"gemini": gemini, "ollama": oll, "fake": {"model": "scripted", "available": True}}
