"""
Cached resources and shared helpers. Everything slow (provider probes, model load, repo index) is cached here
so a Streamlit rerun only re-draws widgets.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable

import streamlit as st

from docsync.config import REPO_ROOT, load_config, model_for
from docsync.llm.factory import provider_status
from docsync.models import RunResult
from docsync.pipeline import build_index

DEMO_ROOT = Path(tempfile.gettempdir()) / "docsync_dashboard_demo"


def prefer_ipv4_ollama() -> None:
    """On Windows "localhost" tries ::1 first and Ollama listens on 127.0.0.1 only, so every request (status probe
    and LLM call) waited ~2 s for the IPv6 attempt. Rewrites the URL for this process only; .env is untouched."""
    url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    if "//localhost" in url:
        os.environ["OLLAMA_BASE_URL"] = url.replace("//localhost", "//127.0.0.1", 1)
PROVIDER_LABELS = {"gemini": "Gemini", "ollama": "Ollama local"}


@st.cache_data(ttl=30, show_spinner=False)
def _base_config() -> dict[str, Any]:
    # YAML parsing was most of a rerun's cost; cache_data hands every caller its own copy
    return load_config()


def config(provider: str | None = None) -> dict[str, Any]:
    """A private copy per call, so a provider override never leaks between pages."""
    cfg = _base_config()
    if provider:
        cfg["llm"]["provider"] = provider
    return cfg


@st.cache_data(ttl=15, show_spinner=False)
def status() -> dict[str, dict]:
    # 15 s TTL: the header lamps stay live without probing Ollama on every widget click
    return provider_status(config())


@st.cache_resource(show_spinner=False)
def embedding_warmup() -> dict[str, Any]:
    """Load MiniLM in a background thread once per process, so the first paint never waits ~12 s for torch.
    Then pre-build the dense index of this repo at HEAD: Ask and full-mode checks of HEAD reuse it at once."""
    state: dict[str, Any] = {"state": "loading", "error": "", "seconds": None, "index_chunks": None}

    def work() -> None:
        t0 = time.perf_counter()
        try:
            from docsync.retrieval.embeddings import dense_available, load_embedding_model

            if not dense_available():
                state.update(state="unavailable", error="sentence-transformers / faiss not installed")
                return
            cfg = load_config()  # plain call: st.cache_* needs a script context this thread does not have
            load_embedding_model(cfg["retrieval"]["embedding_model"])
            state.update(state="ready", seconds=round(time.perf_counter() - t0, 1))
            head = head_sha(str(REPO_ROOT))
            if head:  # same cache key as run_check(..., head) and repo_index(..., "auto")
                state["index_chunks"] = len(build_index(str(REPO_ROOT), cfg, cache_key=head).chunks)
        except Exception as exc:  # shown in the System page instead of crashing the app
            state.update(state="failed", error=f"{type(exc).__name__}: {exc}"[:300])

    threading.Thread(target=work, name="docsync-embed-warmup", daemon=True).start()
    return state


def git(repo: str | Path, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=str(repo), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git {' '.join(args)} failed")
    return proc.stdout.strip()


@st.cache_data(ttl=30, show_spinner=False)
def recent_commits(repo: str, n: int = 15) -> list[tuple[str, str]]:
    """[(short sha, subject)] newest first; empty when the path is not a git repo."""
    try:
        out = git(repo, "log", f"-{n}", "--pretty=format:%h\t%s")
    except (RuntimeError, OSError):
        return []
    return [tuple(line.split("\t", 1)) for line in out.splitlines() if "\t" in line]


def head_sha(repo: str) -> str | None:
    try:
        return git(repo, "rev-parse", "HEAD")
    except (RuntimeError, OSError):
        return None


@st.cache_resource(show_spinner=False, max_entries=4)
def repo_index(repo: str, head: str | None, backend: str):
    """Index keyed by HEAD sha and vector backend; a new commit gives a new index."""
    cfg = config()
    cfg["retrieval"]["embedding_backend"] = backend
    return build_index(repo, cfg, cache_key=head or f"nohead-{time.time()}")


def _force_remove(func: Callable, path: str, _exc: object) -> None:
    # git marks pack files read-only on Windows; clear the flag and retry
    Path(path).chmod(stat.S_IWRITE)
    func(path)


def fresh_demo_dir() -> Path:
    """A new folder per demo run: old runs are removed first, so the panel always sees a clean 3-commit repo."""
    if DEMO_ROOT.exists():
        try:
            shutil.rmtree(DEMO_ROOT, onexc=_force_remove)
        except OSError:
            pass  # a file still locked by another process; the new run gets its own folder anyway
    path = DEMO_ROOT / f"run_{time.time_ns()}" / "demo_repo"
    path.parent.mkdir(parents=True)
    return path


def provider_problem(provider: str) -> str | None:
    """Plain-language reason the provider cannot run now, or None when it can."""
    s = status()
    if provider == "gemini" and not s["gemini"]["available"]:
        return ("No Gemini key found. Add `GEMINI_API_KEY=...` (and optionally `GEMINI_API_KEY_2`..) to `.env` "
                "in the DocSync folder, then reload this page.")
    if provider == "ollama":
        o = s["ollama"]
        if not o["reachable"]:
            return (f"Ollama is not reachable at {o['url']}. Start it with `./start.ps1` (starts the portable "
                    "Ollama on the GPU) or `ollama serve`, then reload.")
        if not o["available"]:
            return f"Ollama is up but `{o['model']}` is not pulled. Run `ollama pull {o['model']}`."
    return None


def run_controls(key: str) -> tuple[str, str]:
    """Mode + provider selector shared by the run pages. Returns (mode, provider)."""
    c1, c2 = st.columns([1, 1.8])
    mode = c1.segmented_control("Mode", ["fast", "full"], default="fast", key=f"{key}_mode", required=True,
                                format_func=lambda m: {"fast": "Fast · rules", "full": "Full · RAG + LLM"}[m],
                                help="Fast: deterministic AST rule engine, no LLM. Full: hybrid retrieval + LLM "
                                     "judge; rule-proven drift is never overruled.")
    provider = c2.segmented_control("Judge model", list(PROVIDER_LABELS), default=config()["llm"]["provider"],
                                    key=f"{key}_provider", required=True, disabled=mode != "full",
                                    format_func=lambda p: f"{PROVIDER_LABELS[p]} · {model_for(config(), p)}")
    return mode or "fast", provider or "gemini"


def run_with_status(label: str, fn: Callable[[Callable[[str, float], None]], RunResult]) -> RunResult | None:
    """Run a pipeline call inside st.status, streaming its progress callback as steps."""
    with st.status(label, expanded=True) as box:
        bar = st.progress(0.0)
        seen: list[str] = []

        def progress(msg: str, frac: float) -> None:
            bar.progress(min(1.0, max(0.0, frac)), text=msg)
            if msg not in seen and msg != "Done":
                seen.append(msg)
                st.write(f"· {msg}")

        t0 = time.perf_counter()
        try:
            result = fn(progress)
        except Exception as exc:
            box.update(label=f"{label}: failed", state="error", expanded=True)
            st.error(f"{type(exc).__name__}: {exc}")
            return None
        box.update(label=f"{label}: done in {time.perf_counter() - t0:.1f} s", state="complete", expanded=False)
        return result


def repo_root() -> str:
    return str(REPO_ROOT)
