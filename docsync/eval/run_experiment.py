"""
Experiment runner for the DocSync benchmark.
Input: an experiments/configs/*.yaml file (cases, split, provider, model, top_k), optional CLI overrides.
Output: experiments/results/<id>_<time>.json with every per-case prediction and metric, and a Markdown report
rendered only from that JSON. Experiments:
  E1 methods  M1 rules | M2 LLM-only (name-matched docs, no retrieval) | M3 RAG+LLM (hybrid retrieval)
              | M4 hybrid judge (rules + LLM, what `check --mode full` ships)
  E2 retrieval  BM25 vs vector vs hybrid RRF: Recall@1/3 and MRR of the gold doc chunk
Runs with the scripted test model are stamped smoke_test=true and their report says it is not a result.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from docsync.config import REPO_ROOT, normalize_config
from docsync.drift.judge import judge_drift
from docsync.drift.rule_based import rule_based_check
from docsync.eval.benchmark_gen import BenchmarkCase, generate_benchmark_cases
from docsync.eval.metrics import (
    check_location_overlap,
    compute_classification_metrics,
    mean_reciprocal_rank,
    recall_at_k,
)
from docsync.ingest.code_parser import parse_python_source
from docsync.llm.factory import get_chat_model
from docsync.models import ChangedSymbol, CodeSymbol, DocChunk
from docsync.rag.evidence import build_evidence
from docsync.retrieval.embeddings import build_vector_store, describe_backend
from docsync.retrieval.hybrid import build_query, fuse, hybrid_rank
from docsync.retrieval.lexical import BM25Retriever

METHODS = {
    "M1": "Rules only (AST facts, no LLM)",
    "M2": "LLM only (name-matched docs, no retrieval)",
    "M3": "RAG + LLM (hybrid retrieval)",
    "M4": "Hybrid judge (rules + RAG + LLM)",
}


def _symbol(code: str, case: BenchmarkCase) -> CodeSymbol:
    parsed = parse_python_source(code, case.file)
    sym = parsed[0] if parsed else CodeSymbol(name=case.symbol_name, file=case.file, start_line=1, end_line=1,
                                              code=code)
    lo, hi = case.line_range
    return sym.model_copy(update={"name": case.symbol_name, "file": case.file, "start_line": lo, "end_line": hi})


def case_to_changed(case: BenchmarkCase) -> ChangedSymbol:
    """The benchmark case as the pipeline sees a real change: new symbol (with code!) plus the old one."""
    old = _symbol(case.old_code, case)
    return ChangedSymbol(symbol=_symbol(case.new_code, case), old_code=case.old_code, old_symbol=old)


def build_doc_pool(cases: list[BenchmarkCase]) -> list[DocChunk]:
    """One chunk per distinct gold documentation location (all splits), so every case has distractors."""
    pool: dict[str, DocChunk] = {}
    for c in cases:
        cid = f"{c.gold_doc_file}:{c.gold_doc_lines[0]}"
        if cid not in pool:
            kind = "docstring" if c.gold_doc_kind == "docstring" else (
                "rst_section" if c.gold_doc_file.endswith(".rst") else "md_section")
            pool[cid] = DocChunk(id=cid, file=c.gold_doc_file, start_line=c.gold_doc_lines[0],
                                 end_line=c.gold_doc_lines[1], kind=kind, text=c.gold_doc_text,
                                 mentioned_symbols=[c.symbol_name])
    return list(pool.values())


def _name_matched(case: BenchmarkCase, pool: list[DocChunk], k: int) -> list[DocChunk]:
    return [d for d in pool if case.symbol_name in d.text or case.symbol_name in d.mentioned_symbols][:k]


def evaluate_method(method: str, cases: list[BenchmarkCase], pool: list[DocChunk], cfg: dict) -> dict[str, Any]:
    top_k = cfg["retrieval"]["top_k"]
    lexical = BM25Retriever(pool)
    vectors = build_vector_store(pool, cfg["retrieval"]["embedding_backend"], cfg["retrieval"]["embedding_model"])
    model = None if method == "M1" else get_chat_model(cfg["llm"]["provider"], cfg=cfg)
    y_true, y_pred, records = [], [], []
    start = time.perf_counter()

    for case in cases:
        cs = case_to_changed(case)
        if method in ("M1", "M2"):
            candidates = _name_matched(case, pool, top_k)
        else:
            candidates = [r.chunk for r in hybrid_rank(cs, pool, lexical, vectors, None, top_k=top_k)]
        flagged, location_ok, decisions, fact_ok = False, False, [], None
        judged: list[dict] = []
        for doc in candidates:
            evidence = build_evidence(cs, doc, callers=None)
            if method == "M1":
                dec, rep = rule_based_check(cs, doc)
            else:
                dec, rep = judge_drift(cs, doc, evidence, model, repo_name=case.repo,
                                       prompt_version=cfg["prompts"]["judge"], repair=method != "M2")
                if method == "M4" and dec.decision != "DRIFT":
                    rule_dec, rule_rep = rule_based_check(cs, doc)
                    if rule_dec.decision == "DRIFT":
                        dec, rep = rule_dec, rule_rep
            decisions.append(dec.decision)
            judged.append({"doc": f"{doc.file}:{doc.start_line}", "decision": dec.decision, "reason": dec.reason[:240]})
            if dec.decision == "DRIFT" and dec.evidence_ids:
                flagged = True
                if check_location_overlap(doc.file, (doc.start_line, doc.end_line),
                                          case.gold_doc_file, tuple(case.gold_doc_lines)):
                    location_ok = True
                    if rep and case.expected_fact:
                        fact_ok = case.expected_fact.lower() in rep.new_text.lower()
                break
        # Positive cases count as found only when the flagged doc is the gold location (see docs/evaluation.md)
        pred = "DRIFT" if flagged and (case.label == "NO_DRIFT" or location_ok) else "NO_DRIFT"
        y_true.append(case.label)
        y_pred.append(pred)
        records.append({"case_id": case.case_id, "symbol": case.symbol_name, "mutation": case.mutation_type,
                        "gold_kind": case.gold_doc_kind, "label": case.label, "prediction": pred,
                        "decisions": decisions, "location_correct": location_ok, "repair_has_fact": fact_ok,
                        "judged": judged})

    metrics = compute_classification_metrics(y_true, y_pred, pos_label="DRIFT")
    metrics["f1_note"] = "Wilson 95% intervals are on precision and recall (counts are small)"
    all_decisions = [d for r in records for d in r["decisions"]]
    metrics["uncertain_rate"] = round(all_decisions.count("UNCERTAIN") / max(1, len(all_decisions)), 4)
    metrics["model_error_rate"] = round(all_decisions.count("MODEL_ERROR") / max(1, len(all_decisions)), 4)
    metrics["seconds_total"] = round(time.perf_counter() - start, 2)
    metrics["seconds_per_case"] = round(metrics["seconds_total"] / max(1, len(cases)), 3)
    usage = model.usage if model else None
    metrics["llm_calls"] = usage.calls if usage else 0
    metrics["input_tokens"] = usage.input_tokens if usage else 0
    metrics["output_tokens"] = usage.output_tokens if usage else 0
    metrics["by_model"] = dict(usage.by_model) if usage else {}
    fixes = [r["repair_has_fact"] for r in records if r["repair_has_fact"] is not None]
    metrics["repairs_with_expected_fact"] = f"{sum(fixes)}/{len(fixes)}" if fixes else "0/0"
    return {"method": method, "description": METHODS[method], "metrics": metrics,
            "per_mutation": per_mutation(records), "records": records}


def per_mutation(records: list[dict]) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "correct": 0})
    for r in records:
        out[r["mutation"]]["n"] += 1
        out[r["mutation"]]["correct"] += int(r["label"] == r["prediction"])
    return dict(out)


def evaluate_retrieval(cases: list[BenchmarkCase], pool: list[DocChunk], cfg: dict) -> dict[str, Any]:
    """E2: is the gold doc chunk ranked first for each case? (positives and negatives alike)."""
    lexical = BM25Retriever(pool)
    vectors = build_vector_store(pool, cfg["retrieval"]["embedding_backend"], cfg["retrieval"]["embedding_model"])
    gold = [f"{c.gold_doc_file}:{c.gold_doc_lines[0]}" for c in cases]
    runs: dict[str, list[list[str]]] = {"bm25": [], "vector": [], "hybrid_rrf": []}
    for case in cases:
        cs = case_to_changed(case)
        q = build_query(cs)
        bm = [d for d, _ in lexical.search(q, top_k=5)]
        ve = [d for d, _ in vectors.search(q, top_k=5)]
        fused = sorted(fuse({"bm25": bm, "vector": ve}, cfg["retrieval"]["rrf_k"]).values(),
                       key=lambda e: e.score, reverse=True)
        runs["bm25"].append([d.id for d in bm])
        runs["vector"].append([d.id for d in ve])
        runs["hybrid_rrf"].append([e.chunk.id for e in fused])
    result = {"pool_size": len(pool), "vector_backend": describe_backend(vectors), "modes": {}}
    for name, ranked in runs.items():
        result["modes"][name] = {"Recall@1": recall_at_k(ranked, gold, 1), "Recall@3": recall_at_k(ranked, gold, 3),
                                 "MRR": mean_reciprocal_rank(ranked, gold)}
    by_kind: dict[str, dict] = {}
    for kind in ("doc_file", "docstring"):
        idx = [i for i, c in enumerate(cases) if c.gold_doc_kind == kind]
        if idx:
            by_kind[kind] = {"n": len(idx), "hybrid_Recall@1": recall_at_k([runs["hybrid_rrf"][i] for i in idx],
                                                                           [gold[i] for i in idx], 1)}
    result["by_gold_kind"] = by_kind
    return result


def _load_cases(path: Path) -> list[BenchmarkCase]:
    if path.is_file():
        return [BenchmarkCase(**c) for c in json.loads(path.read_text(encoding="utf-8"))]
    return generate_benchmark_cases(seed=42)


def run_experiment_suite(config_path: str, provider: str | None = None, model: str | None = None,
                         split: str | None = None, methods: list[str] | None = None,
                         prompt: str | None = None) -> dict[str, Any]:
    cfg_file = Path(config_path)
    if not cfg_file.is_file() and (REPO_ROOT / config_path).is_file():
        cfg_file = REPO_ROOT / config_path
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Experiment config not found: {config_path}")
    exp = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}
    llm = dict(exp.get("llm") or {})
    if provider:
        llm["provider"] = provider
    if model:
        llm["models"] = {llm.get("provider", "gemini"): model}
    elif llm.get("model"):  # older configs: llm.model
        llm["models"] = {llm.get("provider", "gemini"): llm.pop("model")}
    prompts = dict(exp.get("prompts") or {})
    if prompt:
        prompts["judge"] = prompt.upper()
    cfg = normalize_config({"llm": llm, "retrieval": exp.get("retrieval", {}), "prompts": prompts})

    def resolve(p: str) -> Path:
        path = Path(p)
        return path if path.is_absolute() else REPO_ROOT / path

    all_cases = _load_cases(resolve(exp.get("cases_path", "experiments/cases/cases.json")))
    split = split or exp.get("split", "test")
    cases = all_cases if split == "all" else [c for c in all_cases if c.split == split] or all_cases
    pool = build_doc_pool(all_cases)
    is_smoke = bool(exp.get("smoke_test")) or cfg["llm"]["provider"] == "fake"

    data: dict[str, Any] = {
        "experiment_id": exp.get("experiment_id", "E1_E2"),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "smoke_test": is_smoke,
        "provider": cfg["llm"]["provider"],
        "model": cfg["llm"]["models"].get(cfg["llm"]["provider"], ""),
        "prompt_version": cfg["prompts"]["judge"],
        "split": split,
        "case_count": len(cases),
        "positives": sum(c.label == "DRIFT" for c in cases),
        "negatives": sum(c.label == "NO_DRIFT" for c in cases),
        "verified_cases": sum(1 for c in cases if c.verified_by),
        "label_audit": audit_labels(cases),
        "doc_pool_size": len(pool),
        "methods": {},
    }
    for m in methods or list(METHODS):
        data["methods"][m] = evaluate_method(m, cases, pool, cfg)
    data["retrieval_comparison"] = evaluate_retrieval(cases, pool, cfg)

    out_dir = resolve(exp.get("out_dir", "experiments/results"))
    rep_dir = resolve(exp.get("reports_dir", "experiments/reports"))
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    tag = data["provider"] + ("" if data["prompt_version"] == "V1" else f"_{data['prompt_version'].lower()}")
    prefix = "smoke" if is_smoke else f"{data['experiment_id'].lower()}_{tag}"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path, md_path = out_dir / f"{prefix}_{ts}.json", rep_dir / f"{prefix}_{ts}.md"
    text, md = json.dumps(data, indent=2), generate_experiment_markdown_report(data)
    json_path.write_text(text, encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")
    if not is_smoke:
        (out_dir / f"latest_{tag}.json").write_text(text, encoding="utf-8")
        (rep_dir / f"latest_{tag}.md").write_text(md, encoding="utf-8")
    return {"json_path": json_path, "md_path": md_path, "result": data}


def generate_experiment_markdown_report(data: dict[str, Any]) -> str:
    """Render the report from experiment JSON only (no hand-typed numbers)."""
    head = ("# SMOKE TEST — pipeline check only, NOT a result\n\n> Scripted test model; checks plumbing offline."
            if data.get("smoke_test") else f"# DocSync evaluation — {data.get('experiment_id')}")
    lines = [
        head, "",
        f"**Date:** {data['timestamp']} · **Judge model:** `{data['provider']}:{data['model']}` · "
        f"**Prompt:** {data.get('prompt_version')} · **Split:** {data['split']} ({data['case_count']} cases: "
        f"{data['positives']} drift, {data['negatives']} no-drift) · **Doc pool:** {data['doc_pool_size']} chunks",
        "",
        "## E1: Method Comparison Matrix",
        "",
        "| Method | TP | FP | TN | FN | Precision [95% CI] | Recall [95% CI] | F1 | LLM calls | Tokens in/out "
        "| s/case |",
        "|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|",
    ]
    for name, m in data["methods"].items():
        x = m["metrics"]
        p_ci, r_ci = x["precision_ci95"], x["recall_ci95"]
        lines.append(
            f"| **{name}** {m['description']} | {x['tp']} | {x['fp']} | {x['tn']} | {x['fn']} | "
            f"{x['precision']:.2f} [{p_ci[0]:.2f}, {p_ci[1]:.2f}] | {x['recall']:.2f} [{r_ci[0]:.2f}, {r_ci[1]:.2f}] | "
            f"{x['f1']:.2f} | {x['llm_calls']} | {x['input_tokens']}/{x['output_tokens']} | {x['seconds_per_case']} |")
    lines += ["", "### Correct predictions per mutation type", ""]
    muts = sorted({k for m in data["methods"].values() for k in m["per_mutation"]})
    lines += ["| Mutation | " + " | ".join(data["methods"]) + " |", "|---|" + "---:|" * len(data["methods"])]
    for mu in muts:
        row = [f"{m['per_mutation'].get(mu, {}).get('correct', 0)}/{m['per_mutation'].get(mu, {}).get('n', 0)}"
               for m in data["methods"].values()]
        lines.append(f"| {mu} | " + " | ".join(row) + " |")

    r = data["retrieval_comparison"]
    lines += ["", "## E2: Retrieval Comparison", "",
              f"Gold chunk ranking over a pool of {r['pool_size']} chunks · vector backend: {r['vector_backend']}", "",
              "| Retriever | Recall@1 | Recall@3 | MRR |", "|---|---:|---:|---:|"]
    for mode, v in r["modes"].items():
        lines.append(f"| {mode} | {v['Recall@1']:.2f} | {v['Recall@3']:.2f} | {v['MRR']:.3f} |")
    for kind, v in r.get("by_gold_kind", {}).items():
        lines.append(f"\n- Hybrid Recall@1 when the gold doc is a {kind}: {v['hybrid_Recall@1']:.2f} (n={v['n']})")
    audit = data.get("label_audit") or []
    if audit:
        lines += ["", "## Label audit (needs human review)", "",
                  f"{len(audit)} DRIFT case(s) have a gold doc that contains none of the identifiers or values the "
                  "mutation removed, so the doc text alone cannot confirm the drift. They are still scored above.", "",
                  "| Case | Mutation | Removed by the mutation | Gold doc |", "|---|---|---|---|"]
        for a in audit:
            lines.append(f"| {a['case_id']} | {a['mutation']} | `{a['removed']}` | {a['gold_doc']} |")
    lines += ["", "---",
              "Counts are small: one case moves recall by ~6-12 points, so differences of one or two cases are noise. "
              "Generated from the JSON next to this file by `docsync evaluate`."]
    return "\n".join(lines)



def audit_labels(cases: list[BenchmarkCase]) -> list[dict[str, str]]:
    """DRIFT cases whose label cannot be confirmed automatically, for human review (they are still scored):
    - code unchanged: the mutation only edited comments/docstrings, so the code contract did not change;
    - fact not in doc: the gold doc contains none of the identifiers/values the mutation removed."""
    import re

    from docsync.ingest.code_parser import contract_fingerprint

    flagged = []
    for c in cases:
        if c.label != "DRIFT":
            continue
        reason = ""
        if contract_fingerprint(c.old_code) == contract_fingerprint(c.new_code):
            reason = "code unchanged (mutation edited only the docstring)"
        removed = set(re.findall(r"[A-Za-z_]\w*|\d+", c.old_code)) - set(re.findall(r"[A-Za-z_]\w*|\d+", c.new_code))
        doc_tokens = set(re.findall(r"[A-Za-z_]\w*|\d+", c.gold_doc_text))
        if not reason and removed and not (removed & doc_tokens):
            reason = "changed fact not mentioned in the gold doc"
        if reason:
            flagged.append({"case_id": c.case_id, "mutation": c.mutation_type, "reason": reason,
                            "removed": ", ".join(sorted(removed)) or "-", "gold_doc": c.gold_doc_text[:120]})
    return flagged
