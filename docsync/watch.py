"""
Watchdog file-system and production service-health monitoring for DocSync.
1. Real-time repository monitoring via Python's `watchdog` library: detects `.py`, `.md`, and `.rst`
   saves, runs AST + rule/LLM drift checks against HEAD, and logs alerts to `.docsync_cache/watchdog_events.jsonl`.
2. Service health monitoring: probes Gemini key pool, Ollama, Sourcegraph `/healthz`, Streamlit
   `/_stcore/health`, and dense embeddings, logging snapshots to `.docsync_cache/service_health.jsonl`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import requests

from docsync.config import load_config, load_env_file, model_for, normalize_config
from docsync.ingest.code_parser import contract_fingerprint, parse_python_file, parse_python_source, to_posix
from docsync.llm.factory import provider_status
from docsync.models import ChangedSymbol
from docsync.pipeline import _run, build_index, effective_config
from docsync.retrieval.embeddings import dense_available

WATCHED_SUFFIXES = (".py", ".md", ".rst")
DEFAULT_IGNORES = (
    "venv/",
    ".venv/",
    ".git/",
    ".docsync_cache/",
    "results/",
    "demo_output/",
    "__pycache__/",
    "build/",
    "dist/",
    "node_modules/",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    """Append one JSON record to a JSONL log file under `.docsync_cache/`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def read_recent_jsonl(path: Path, limit: int = 20) -> list[dict[str, Any]]:
    """Read up to the most recent `limit` JSONL records (newest first)."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return list(reversed(rows[-limit:]))


def _probe_http(url: str, timeout_s: float = 3.0) -> tuple[bool, float, str]:
    start = time.perf_counter()
    try:
        resp = requests.get(url, timeout=timeout_s)
        ms = round((time.perf_counter() - start) * 1000.0, 1)
        if 200 <= resp.status_code < 400:
            return True, ms, f"HTTP {resp.status_code}"
        return False, ms, f"HTTP {resp.status_code}"
    except requests.RequestException as exc:
        ms = round((time.perf_counter() - start) * 1000.0, 1)
        return False, ms, str(exc)[:120]


def check_services_health(
    cfg: dict[str, Any] | None = None,
    dashboard_port: int = 8501,
) -> dict[str, Any]:
    """Probe DocSync's runtime and production dependencies and return a structured health report."""
    load_env_file()
    conf = normalize_config(cfg)
    status = provider_status(conf)
    services: list[dict[str, Any]] = []

    g = status["gemini"]
    services.append({
        "service": "Gemini API",
        "status": "healthy" if g["available"] else "unconfigured",
        "latency_ms": None,
        "detail": f"{g['keys']} key(s) · {g['model']}" if g["available"] else "GEMINI_API_KEY not set",
    })

    o = status["ollama"]
    oll_ok, oll_ms, oll_msg = _probe_http(f"{o['url'].rstrip('/')}/api/tags", timeout_s=2.0)
    if oll_ok and o["available"]:
        oll_state, oll_detail = "healthy", f"{o['model']} ready ({oll_msg})"
    elif oll_ok:
        oll_state, oll_detail = "degraded", f"up, but {o['model']} not pulled"
    else:
        oll_state, oll_detail = "down", oll_msg
    services.append({
        "service": "Ollama Server",
        "status": oll_state,
        "latency_ms": oll_ms,
        "detail": oll_detail,
    })

    sg_url = (os.getenv("SOURCEGRAPH_URL") or conf["retrieval"].get("sourcegraph_url") or "").strip().rstrip("/")
    if sg_url:
        sg_ok, sg_ms, sg_msg = _probe_http(f"{sg_url}/healthz", timeout_s=3.0)
        services.append({
            "service": "Sourcegraph OSS",
            "status": "healthy" if sg_ok else "down",
            "latency_ms": sg_ms,
            "detail": f"{sg_url} ({sg_msg})",
        })
    else:
        services.append({
            "service": "Sourcegraph OSS",
            "status": "unconfigured",
            "latency_ms": None,
            "detail": "LocalSearchProvider fallback active",
        })

    dash_ok, dash_ms, dash_msg = _probe_http(f"http://127.0.0.1:{dashboard_port}/_stcore/health", timeout_s=2.0)
    services.append({
        "service": "Streamlit Dashboard",
        "status": "healthy" if dash_ok else "down",
        "latency_ms": dash_ms,
        "detail": f":{dashboard_port} ({dash_msg})",
    })

    emb_ok = dense_available()
    services.append({
        "service": "Dense Embeddings",
        "status": "healthy" if emb_ok else "degraded",
        "latency_ms": None,
        "detail": conf["retrieval"]["embedding_model"] if emb_ok else "TF-IDF fallback",
    })

    has_down = any(s["status"] == "down" for s in services)
    return {
        "timestamp": _utc_now(),
        "overall_status": "degraded" if has_down else "healthy",
        "default_provider": f"{conf['llm']['provider']}:{model_for(conf)}",
        "services": services,
    }


def is_watched_path(rel_path: str, ignore_paths: tuple[str, ...] | list[str] = DEFAULT_IGNORES) -> bool:
    """Return True if `rel_path` is a watched source/doc file and not inside an ignored directory."""
    rel = to_posix(rel_path).lstrip("./")
    if not rel or not rel.endswith(WATCHED_SUFFIXES):
        return False
    return not any(rel.startswith(ign) or f"/{ign}" in f"/{rel}" for ign in ignore_paths)


def _git_head_file(repo_root: Path, rel_path: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "show", f"HEAD:{to_posix(rel_path)}"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=10,
        )
        return proc.stdout if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _changed_symbols_for_py(repo_root: Path, rel_path: str) -> list[ChangedSymbol]:
    abs_path = repo_root / rel_path
    new_syms = {s.name: s for s in parse_python_file(str(abs_path), str(repo_root))} if abs_path.is_file() else {}
    old_src = _git_head_file(repo_root, rel_path)
    old_syms = {s.name: s for s in parse_python_source(old_src or "", rel_path)}

    changed: list[ChangedSymbol] = []
    for name, sym in new_syms.items():
        old = old_syms.get(name)
        if old is None:
            changed.append(ChangedSymbol(symbol=sym, change_type="added", contract_changed=True))
            continue
        fp_old = contract_fingerprint(old.code)
        fp_new = contract_fingerprint(sym.code)
        same_ast = fp_old is not None and fp_new is not None and fp_old == fp_new
        if sym.code != old.code:
            changed.append(ChangedSymbol(
                symbol=sym,
                old_code=old.code,
                old_symbol=old,
                change_type="modified",
                contract_changed=not same_ast,
            ))
    for name, old in old_syms.items():
        if name not in new_syms:
            changed.append(ChangedSymbol(symbol=old, old_code=old.code, old_symbol=old, change_type="deleted"))
    return changed


def analyze_changed_file(
    repo_path: str,
    file_path: str,
    cfg: dict[str, Any] | None = None,
    mode: str = "fast",
) -> dict[str, Any]:
    """Check documentation drift triggered by a modified `.py`, `.md`, or `.rst` file."""
    root = Path(repo_path).resolve()
    target = Path(file_path).resolve()
    try:
        rel = target.relative_to(root).as_posix()
    except ValueError:
        rel = to_posix(file_path)

    conf = effective_config(normalize_config(cfg), mode)
    t0 = time.perf_counter()
    index = build_index(str(root), conf)

    if rel.endswith(".py"):
        changed = _changed_symbols_for_py(root, rel)
    else:
        mentioned = {
            sym_name
            for chunk in index.chunks
            if chunk.file == rel
            for sym_name in chunk.mentioned_symbols
        }
        changed = [
            ChangedSymbol(symbol=sym, change_type="modified", contract_changed=True)
            for sym in index.symbols.values()
            if sym.kind != "class" and (sym.name in mentioned or sym.name.split(".")[-1] in mentioned)
        ]

    if not changed:
        event = {
            "timestamp": _utc_now(),
            "file": rel,
            "mode": mode,
            "symbols_checked": 0,
            "drift_count": 0,
            "match_count": 0,
            "drifts": [],
            "status": "no_contract_change",
        }
        append_jsonl(root / ".docsync_cache" / "watchdog_events.jsonl", event)
        return event

    result = _run("check", str(root), "HEAD", "WORKTREE", changed, conf, mode, None, None, t0, {}, index=index)
    drifts = [
        {
            "symbol": it.changed_symbol.symbol.name,
            "doc_file": it.candidate_doc.file,
            "lines": f"{it.candidate_doc.start_line}-{it.candidate_doc.end_line}",
            "reason": it.decision.reason,
            "confidence": it.decision.confidence,
        }
        for it in result.items
        if it.decision.decision == "DRIFT"
    ]
    matches = sum(1 for it in result.items if it.decision.decision == "MATCH")
    event = {
        "timestamp": _utc_now(),
        "file": rel,
        "mode": mode,
        "symbols_checked": len(changed),
        "drift_count": len(drifts),
        "match_count": matches,
        "drifts": drifts,
        "status": "drift_detected" if drifts else "ok",
    }
    append_jsonl(root / ".docsync_cache" / "watchdog_events.jsonl", event)
    return event


def watch_repository(
    repo_path: str = ".",
    cfg: dict[str, Any] | None = None,
    mode: str = "fast",
    interval_s: float = 15.0,
    debounce_s: float = 0.5,
    include_services: bool = True,
    once: bool = False,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run Watchdog file-system monitoring and periodic service health checks."""
    from watchdog.events import FileSystemEvent, FileSystemEventHandler
    from watchdog.observers import Observer

    root = Path(repo_path).resolve()
    conf = normalize_config(cfg or load_config())
    ignores = tuple(conf["analysis"].get("ignore_paths", DEFAULT_IGNORES))

    health = check_services_health(conf) if include_services else None
    if health is not None:
        append_jsonl(root / ".docsync_cache" / "service_health.jsonl", health)
        if on_event:
            on_event({"kind": "health", **health})

    if once:
        return {"repo": str(root), "mode": mode, "health": health}

    pending: dict[str, float] = {}
    lock = threading.Lock()

    class _Handler(FileSystemEventHandler):
        def on_any_event(self, event: FileSystemEvent) -> None:
            if event.is_directory or event.event_type not in ("modified", "created", "moved"):
                return
            raw = getattr(event, "dest_path", None) or event.src_path
            try:
                rel = Path(str(raw)).resolve().relative_to(root).as_posix()
            except ValueError:
                return
            if is_watched_path(rel, ignores):
                with lock:
                    pending[rel] = time.monotonic()

    observer = Observer()
    observer.schedule(_Handler(), str(root), recursive=True)
    observer.start()
    last_health = time.monotonic()

    def _emit(msg: dict[str, Any]) -> None:
        if on_event:
            on_event(msg)
        else:
            print(json.dumps(msg), file=sys.stdout, flush=True)

    try:
        while True:
            time.sleep(0.25)
            now = time.monotonic()
            ready: list[str] = []
            with lock:
                for rel, ts in list(pending.items()):
                    if now - ts >= debounce_s:
                        ready.append(rel)
                        del pending[rel]
            for rel in ready:
                ev = analyze_changed_file(str(root), str(root / rel), cfg=conf, mode=mode)
                _emit({"kind": "file", **ev})
            if include_services and now - last_health >= interval_s:
                last_health = now
                snap = check_services_health(conf)
                append_jsonl(root / ".docsync_cache" / "service_health.jsonl", snap)
                _emit({"kind": "health", **snap})
    except KeyboardInterrupt:
        pass
    finally:
        observer.stop()
        observer.join(timeout=5)
    return {"repo": str(root), "mode": mode, "health": health}
