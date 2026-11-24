"""
DocSync pipeline: the stages of a check, called in order.
Input: repository path, base/head commits (check) or just the working tree (scan), config dict, mode.
Output: RunResult (JSON-serialisable) with every judged (symbol, doc) pair, timings per stage, real token usage
and warnings for anything that did not run as configured.
  check: git diff -> changed symbols -> index -> hybrid retrieval -> evidence -> rules or LLM judge -> repair
  scan : every documented function in the working tree -> same retrieval/judge stages (documentation health)
The repository index is cached per (path, head, config) so repeated runs (dashboard, demo) are fast.
"""

from __future__ import annotations

import os
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docsync import __version__
from docsync.config import normalize_config
from docsync.drift.example_check import check_doc_examples
from docsync.drift.judge import judge_drift
from docsync.drift.repair import make_repair
from docsync.drift.rule_based import rule_based_check
from docsync.ingest.code_parser import parse_python_source
from docsync.ingest.doc_parser import extract_docstring_chunks, parse_doc_text
from docsync.ingest.git_changes import get_changed_symbols, repo_toplevel, resolve_sha, snapshot_files
from docsync.llm.base import ChatModel
from docsync.llm.factory import get_chat_model
from docsync.models import ChangedSymbol, CodeSymbol, DocChunk, DriftDecision, DriftItemResult, RunResult
from docsync.rag.evidence import build_evidence
from docsync.retrieval.code_search import LocalSearchProvider, SourcegraphProvider
from docsync.retrieval.embeddings import build_vector_store, describe_backend
from docsync.retrieval.hybrid import RankedChunk, hybrid_rank
from docsync.retrieval.lexical import BM25Retriever

Progress = Callable[[str, float], None]


@dataclass
class RepoIndex:
    root: Path
    chunks: list[DocChunk]
    symbols: dict[str, CodeSymbol]
    lexical: BM25Retriever
    vectors: Any
    code_search: Any
    retrieval_mode: str
    build_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)


_INDEX_CACHE: dict[tuple, RepoIndex] = {}


def _excluded(rel: str, patterns: list[str]) -> bool:
    return any(rel == p or rel.startswith(p) or f"/{p}" in f"/{rel}" for p in patterns)


def _worktree_files(root: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for pattern in ("*.py", "*.md", "*.rst"):
        for path in root.rglob(pattern):
            try:
                files[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
    return files


def build_index(repo_path: str, cfg: dict[str, Any], cache_key: str | None = None,
                sha: str | None = None) -> RepoIndex:
    """Parse code and docs and build BM25, vector and code-search indexes.
    With `sha`, files are read as committed at that commit; without it, from the working tree."""
    root = Path(repo_path).resolve()
    analysis, retrieval = cfg["analysis"], cfg["retrieval"]
    key = (str(root), cache_key, sha, retrieval["embedding_backend"], retrieval["embedding_model"],
           analysis["chunk_max_chars"]) if (cache_key or sha) else None
    if key and key in _INDEX_CACHE:
        return _INDEX_CACHE[key]

    start = time.perf_counter()
    ignore, doc_exclude = analysis["ignore_paths"], analysis["doc_exclude"]
    files = snapshot_files(str(root), sha) if sha else _worktree_files(root)
    files = {rel: text for rel, text in files.items() if not _excluded(rel, ignore)}
    # Keyed by file:name so same-named functions in different modules never overwrite each other
    symbols: dict[str, CodeSymbol] = {}
    chunks: list[DocChunk] = []
    for rel in sorted(files):
        if rel.endswith(".py"):
            syms = parse_python_source(files[rel], rel)
            symbols.update({f"{s.file}:{s.name}": s for s in syms})
            chunks.extend(extract_docstring_chunks(syms))
        elif not _excluded(rel, doc_exclude):
            chunks.extend(parse_doc_text(files[rel], rel, max_chars=analysis["chunk_max_chars"]))

    warnings: list[str] = []
    vectors = build_vector_store(chunks, retrieval["embedding_backend"], retrieval["embedding_model"])
    if retrieval["embedding_backend"] == "auto" and vectors.backend != "dense":
        warnings.append("Dense embeddings not available; vector retrieval used TF-IDF.")

    local = LocalSearchProvider(str(root), files={r: t for r, t in files.items() if r.endswith(".py")})

    sg_url = os.getenv("SOURCEGRAPH_URL") or retrieval.get("sourcegraph_url", "")
    sg_token = os.getenv("SOURCEGRAPH_TOKEN") or retrieval.get("sourcegraph_token", "")
    code_search = local
    if retrieval.get("use_sourcegraph") or (sg_url and sg_token):
        code_search = SourcegraphProvider(sg_url, sg_token, local, repo=retrieval.get("sourcegraph_repo", ""))

    index = RepoIndex(
        root=root, chunks=chunks, symbols=symbols, lexical=BM25Retriever(chunks), vectors=vectors,
        code_search=code_search, retrieval_mode=f"hybrid RRF (BM25 + {describe_backend(vectors)} + code search)",
        build_seconds=round(time.perf_counter() - start, 3), warnings=warnings,
    )
    if key:
        _INDEX_CACHE[key] = index
    return index


def _mentions(chunk: DocChunk, cs: ChangedSymbol) -> bool:
    names = {cs.symbol.name, cs.symbol.name.split(".")[-1]}
    return any(n in chunk.mentioned_symbols or re.search(rf"(?<![\w]){re.escape(n)}(?![\w])", chunk.text)
               for n in names)


def select_candidates(cs: ChangedSymbol, index: RepoIndex, top_k: int, rrf_k: int) -> list[RankedChunk]:
    """External docs that mention the symbol (best first), then the symbol's own docstring."""
    own_id = f"docstring:{cs.symbol.file}:{cs.symbol.name}"
    ranked = hybrid_rank(cs, index.chunks, index.lexical, index.vectors, index.code_search,
                         top_k=top_k * 3, rrf_k=rrf_k)
    external = [r for r in ranked if r.chunk.id != own_id and _mentions(r.chunk, cs)][:top_k]
    picked = list(external)
    if cs.symbol.docstring and cs.change_type != "deleted":
        own = next((c for c in index.chunks if c.id == own_id), None)
        if own is None:  # symbol from git (base/head) that is not in the working-tree index
            own = extract_docstring_chunks([cs.symbol])[0]
        rank = next((r for r in ranked if r.chunk.id == own_id), None)
        picked.append(rank or RankedChunk(chunk=own, score=0.0, ranks={"own_docstring": 1}))
    return picked


def _judge_pair(cs: ChangedSymbol, cand: RankedChunk, callers, index: RepoIndex, cfg: dict, mode: str,
                model: ChatModel | None, head_sha: str | None, warnings: list[str]) -> DriftItemResult:
    evidence = build_evidence(cs, cand.chunk, callers, cfg["analysis"]["max_code_chars"],
                              cfg["analysis"]["max_doc_chars"])
    rule_decision, rule_repair = rule_based_check(cs, cand.chunk)

    def rule_fix():
        return (make_repair(cand.chunk, rule_repair.new_text, rule_repair.evidence_ids, rule_repair.notes,
                            str(index.root), head_sha) if rule_repair else None)

    if mode == "fast" or model is None:
        decision, repair = rule_decision, rule_fix()
    else:
        decision, repair = judge_drift(cs, cand.chunk, evidence, model, repo_name=index.root.name,
                                       prompt_version=cfg["prompts"]["judge"], repo_path=str(index.root),
                                       head_sha=head_sha)
        # Hybrid judge: the rules check exact facts (defaults, names, exceptions) and are never overruled by a
        # model that missed them; the model adds what rules cannot read (behaviour described in prose).
        if rule_decision.decision == "DRIFT" and decision.decision != "DRIFT":
            warnings.append(f"{cs.symbol.name} vs {cand.chunk.file}: model said {decision.decision}; "
                            f"the rule engine proved a contradiction, so DRIFT is reported.")
            decision = DriftDecision(**{**rule_decision.model_dump(),
                                        "reason": rule_decision.reason + f" (LLM said {decision.decision}.)"})
            repair = rule_fix()
        elif decision.decision == "DRIFT" and repair is None:
            repair = rule_fix()
    if decision.decision != "DRIFT":
        repair = None
    return DriftItemResult(changed_symbol=cs, candidate_doc=cand.chunk, decision=decision, repair=repair,
                           example_checks=check_doc_examples(cand.chunk, index.symbols),
                           retrieval_ranks=cand.ranks)


def effective_config(cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    """fast mode stays ML-free (instant, CI-friendly); full mode uses dense embeddings when installed."""
    if mode == "fast" and cfg["retrieval"]["embedding_backend"] == "auto":
        return {**cfg, "retrieval": {**cfg["retrieval"], "embedding_backend": "tfidf"}}
    return cfg


def _run(kind: str, repo_path: str, base: str, head: str, changed: list[ChangedSymbol], cfg: dict, mode: str,
         head_sha: str | None, progress: Progress | None, t_start: float, timings: dict,
         index: RepoIndex | None = None) -> RunResult:
    def report(msg: str, frac: float) -> None:
        if progress:
            progress(msg, frac)

    report("Indexing code and documentation", 0.15)
    t = time.perf_counter()
    cfg = effective_config(cfg, mode)
    index = index or build_index(repo_path, cfg, sha=head_sha)
    timings["index_s"] = round(time.perf_counter() - t, 3)
    warnings = list(index.warnings)
    if hasattr(index.code_search, "sourcegraph_used"):  # cached index: report this run's Sourcegraph use only
        index.code_search.sourcegraph_used = False
        index.code_search.last_error = ""

    model = None
    if mode == "full":
        model = get_chat_model(cfg["llm"]["provider"], cfg=cfg, max_calls=int(cfg["llm"]["max_calls_per_run"]))

    items: list[DriftItemResult] = []
    to_check = [cs for cs in changed if cs.contract_changed]
    for skipped in (cs for cs in changed if not cs.contract_changed):
        warnings.append(f"{skipped.symbol.name}: only comments/formatting changed (identical AST); not judged.")
    t_ret = t_judge = 0.0
    for n, cs in enumerate(to_check, start=1):
        report(f"Checking {cs.symbol.name} ({n}/{len(to_check)})", 0.2 + 0.75 * (n - 1) / max(1, len(to_check)))
        t = time.perf_counter()
        candidates = select_candidates(cs, index, cfg["retrieval"]["top_k"], cfg["retrieval"]["rrf_k"])
        callers = index.code_search.search(f"{cs.symbol.name.split('.')[-1]}(", cfg["retrieval"]["callers_limit"])
        t_ret += time.perf_counter() - t
        t = time.perf_counter()
        for cand in candidates:
            items.append(_judge_pair(cs, cand, callers, index, cfg, mode, model, head_sha, warnings))
        t_judge += time.perf_counter() - t
    timings.update(retrieval_s=round(t_ret, 3), judge_s=round(t_judge, 3),
                   total_seconds=round(time.perf_counter() - t_start, 3))

    usage = model.usage if model else None
    token_usage: dict[str, Any] = {"llm_calls": 0, "input_tokens": 0, "output_tokens": 0, "measured": True}
    if usage:
        token_usage.update(llm_calls=usage.calls, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                           llm_errors=usage.errors, llm_latency_s=usage.latency_s, by_model=dict(usage.by_model),
                           measured=model.provider != "fake")
        price = cfg["llm"].get("price_per_million", {}).get(model.model)
        if price:
            token_usage["cost_usd"] = round((usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1e6, 6)
        cap = cfg["llm"]["max_calls_per_run"]
        if usage.calls >= cap:
            warnings.append(f"LLM call cap ({cap}) reached; remaining pairs were not judged by the model.")
    if getattr(index.code_search, "last_error", ""):
        warnings.append(f"Sourcegraph unreachable, local search used: {index.code_search.last_error}")
    report("Done", 1.0)

    return RunResult(
        run_id=uuid.uuid4().hex[:8], kind=kind, repo=index.root.name, base=base, head=head, mode=mode,
        provider=model.provider if model else "rules", model=_model_label(model),
        retrieval_mode=index.retrieval_mode,
        sourcegraph_used=bool(getattr(index.code_search, "sourcegraph_used", False)),
        prompt_versions={"judge": cfg["prompts"]["judge"], "repair": cfg["prompts"]["repair"]} if model else {},
        changed_symbols=changed, items=items, timings=timings, token_usage=token_usage,
        warnings=list(dict.fromkeys(warnings)), created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        docsync_version=__version__,
    )


def run_check(repo_path: str, base_sha: str, head_sha: str, config: dict[str, Any] | None = None,
              mode: str = "fast", progress: Progress | None = None) -> RunResult:
    """Check the documentation affected by the changes between two commits."""
    t0 = time.perf_counter()
    cfg = normalize_config(config)
    repo_path = repo_toplevel(repo_path)  # diff paths are relative to the repository root
    base_full, head_full = resolve_sha(repo_path, base_sha), resolve_sha(repo_path, head_sha)
    if progress:
        progress("Reading git diff", 0.05)
    t = time.perf_counter()
    changed = get_changed_symbols(repo_path, base_full, head_full, ignore_paths=cfg["analysis"]["ignore_paths"])
    timings = {"diff_s": round(time.perf_counter() - t, 3)}
    return _run("check", repo_path, base_full, head_full, changed, cfg, mode, head_full, progress, t0, timings)


def run_scan(repo_path: str, config: dict[str, Any] | None = None, mode: str = "fast",
             progress: Progress | None = None, limit: int | None = None) -> RunResult:
    """Audit every documented function/method in the working tree (no diff needed)."""
    t0 = time.perf_counter()
    cfg = effective_config(normalize_config(config), mode)
    t = time.perf_counter()
    index = build_index(repo_path, cfg)
    targets = [s for s in index.symbols.values() if s.kind != "class" and (s.params or s.raises)]
    targets.sort(key=lambda s: (s.file, s.start_line))
    changed = [ChangedSymbol(symbol=s, change_type="modified") for s in targets[:limit]]
    timings = {"index_s": round(time.perf_counter() - t, 3)}
    return _run("scan", repo_path, "WORKTREE", "WORKTREE", changed, cfg, mode, None, progress, t0, timings,
                index=index)


def health_summary(result: RunResult) -> dict[str, Any]:
    """Aggregate decisions into counts and a 0-100 documentation health score (share of pairs not drifted)."""
    counts = {k: 0 for k in ("MATCH", "DRIFT", "UNCERTAIN", "MODEL_ERROR")}
    for it in result.items:
        counts[it.decision.decision] += 1
    judged = counts["MATCH"] + counts["DRIFT"]
    score = round(100.0 * counts["MATCH"] / judged, 1) if judged else None
    by_file: dict[str, int] = {}
    for it in result.items:
        if it.decision.decision == "DRIFT":
            by_file[it.candidate_doc.file] = by_file.get(it.candidate_doc.file, 0) + 1
    return {"counts": counts, "pairs": len(result.items), "health_score": score,
            "symbols_checked": len({it.changed_symbol.symbol.name for it in result.items}),
            "drift_by_file": dict(sorted(by_file.items(), key=lambda kv: -kv[1]))}


def _model_label(model: ChatModel | None) -> str:
    """Models that actually answered (fallbacks included); the configured name if no call was made."""
    if model is None:
        return "ast-rules"
    return " + ".join(model.usage.by_model) if model.usage.by_model else model.model
