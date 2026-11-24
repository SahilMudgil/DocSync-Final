"""
Configuration loader for DocSync.
Input: config/default.yaml (or a given YAML file), the process environment and an optional .env file.
Output: one plain dict with every tunable, built as DEFAULTS <- YAML <- environment.
Real environment variables always win over .env so CI secrets are never shadowed by a stale local file.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "default.yaml"

# Every model name lives here (and in config/default.yaml); nothing else hard-codes one.
DEFAULTS: dict[str, Any] = {
    "project": {"name": "docsync"},
    "llm": {
        "provider": "gemini",  # gemini | ollama | fake (tests only)
        "models": {"gemini": "gemini-3.5-flash-lite", "ollama": "qwen2.5-coder:3b", "fake": "scripted"},
        # Used only while the primary model returns HTTP 503 (overloaded); the report counts calls per model
        "fallback_models": {"gemini": ["gemini-3.1-flash-lite", "gemini-3.5-flash"]},
        "temperature": 0.0,
        "timeout_s": 60,
        "max_calls_per_run": 40,
        "max_output_tokens": 768,
        "price_per_million": {},  # model -> [input, output] USD; empty = not reported
    },
    "retrieval": {
        "top_k": 3,
        "rrf_k": 60,
        "embedding_backend": "auto",  # auto | dense | tfidf
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "use_sourcegraph": False,
        "sourcegraph_url": "",
        "sourcegraph_repo": "",
        "callers_limit": 3,
    },
    "analysis": {
        "ignore_paths": ["tests/", "test/", "venv/", ".venv/", ".git/", "build/", "dist/", "docs/_build/",
                         "node_modules/", "site-packages/", ".docsync_cache/", "demo_output/", "results/"],
        "doc_exclude": ["CHANGELOG.md", "PLAN.md", "docs/course/", "experiments/", "docs/explain/",
                        "docs/submissions/", "LICENSE"],
        "max_code_chars": 4000,
        "max_doc_chars": 3000,
        "chunk_max_chars": 1500,
    },
    "prompts": {"judge": "V1", "repair": "V1"},
    "ci": {"fail_on_drift": False, "issue_min_confidence": 0.8, "strict_min_confidence": 0.8},
}

_ENV_LOADED = False


def load_env_file(path: Path | None = None, override: bool = False) -> None:
    """Load KEY=VALUE lines from .env into os.environ. Existing variables win unless override=True."""
    global _ENV_LOADED
    env_path = path or (REPO_ROOT / ".env")
    if not env_path.is_file():
        _ENV_LOADED = True
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if override or key not in os.environ:
            os.environ[key] = value
    _ENV_LOADED = True


# Backward-compatible name used by older modules and the dashboard
_load_env_file = load_env_file


def update_env_value(key: str, value: str) -> None:
    """Set a key in os.environ and persist it in .env (used by the dashboard settings panel)."""
    os.environ[key] = value
    env_path = REPO_ROOT / ".env"
    lines: list[str] = []
    found = False
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith(f"{key}="):
                lines.append(f"{key}={value}")
                found = True
            else:
                lines.append(line)
    if not found:
        lines.append(f"{key}={value}")
    env_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of base with override merged in recursively (override wins)."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _resolve(config_path: str | os.PathLike[str] | None) -> Path | None:
    if config_path is None:
        return DEFAULT_CONFIG_PATH
    path = Path(config_path)
    if path.is_file():
        return path
    # Relative paths such as "config/default.yaml" also work when run from another directory
    candidate = REPO_ROOT / path
    return candidate if candidate.is_file() else None


def load_config(config_path: str | os.PathLike[str] | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Build the effective configuration: DEFAULTS <- YAML file <- environment <- overrides."""
    if not _ENV_LOADED:
        load_env_file()
    cfg = copy.deepcopy(DEFAULTS)
    path = _resolve(config_path)
    if config_path is not None and path is None:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    if path is not None:
        with open(path, encoding="utf-8") as fh:
            cfg = deep_merge(cfg, yaml.safe_load(fh) or {})

    llm = cfg["llm"]
    provider = os.getenv("DOCSYNC_PROVIDER") or os.getenv("DOCSYNC_LLM_PROVIDER")
    if provider:
        llm["provider"] = provider.strip().lower()
    for name in ("gemini", "ollama"):
        env_model = os.getenv(f"DOCSYNC_{name.upper()}_MODEL")
        if env_model:
            llm["models"][name] = env_model.strip()
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return _env_retrieval(cfg)


def _env_retrieval(cfg: dict[str, Any]) -> dict[str, Any]:
    backend = os.getenv("DOCSYNC_EMBEDDING_BACKEND")
    if backend:
        cfg["retrieval"]["embedding_backend"] = backend.strip().lower()
    return cfg


def normalize_config(cfg: dict[str, Any] | None) -> dict[str, Any]:
    """Fill a partial config dict (as passed by tests and scripts) with DEFAULTS, without reading YAML."""
    return _env_retrieval(deep_merge(DEFAULTS, cfg or {}))


def model_for(cfg: dict[str, Any], provider: str | None = None) -> str:
    """The model name configured for a provider."""
    llm = cfg.get("llm", {})
    prov = (provider or llm.get("provider", "gemini")).lower()
    return llm.get("models", {}).get(prov, "") or DEFAULTS["llm"]["models"].get(prov, "")


class Config:
    """Convenience wrapper kept for the dashboard."""

    @classmethod
    def from_env(cls, config_path: str | None = None) -> dict[str, Any]:
        return load_config(config_path)


load_env_file()
