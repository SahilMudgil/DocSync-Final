"""
Render the results tables of docs/evaluation.md from experiments/results/latest_<provider>.json.
Input: the latest result file for each provider that has one (gemini, ollama).
Output: the text between the AUTO-GENERATED markers in docs/evaluation.md is replaced; the hand-written
interpretation outside the markers is kept. No number in those tables is typed by hand.
Usage: python scripts/build_evaluation_doc.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "evaluation.md"
START, END = "<!-- AUTO-GENERATED: start -->", "<!-- AUTO-GENERATED: end -->"

sys.path.insert(0, str(ROOT))
from docsync.eval.run_experiment import _load_cases, audit_labels  # noqa: E402

AUDIT = audit_labels(_load_cases(ROOT / "experiments" / "cases" / "cases.json"))


def ci(pair: list) -> str:
    return f"[{pair[0]:.2f}, {pair[1]:.2f}]"


def tables(name: str, d: dict) -> list[str]:
    out = [f"### Judge: `{d['provider']}:{d['model']}`",
           "",
           f"Run {d['timestamp']} · split **{d['split']}** · {d['case_count']} cases ({d['positives']} drift, "
           f"{d['negatives']} no drift) · doc pool {d['doc_pool_size']} chunks · prompt {d.get('prompt_version', 'V1')} · "
           f"source `experiments/results/{name}`",
           "",
           "| Method | TP | FP | TN | FN | Precision [95% CI] | Recall [95% CI] | F1 | LLM calls | Tokens in / out | s per case | Models that answered |",
           "|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|---|"]
    for m in d["methods"].values():
        x = m["metrics"]
        models = ", ".join(f"{k} ×{v}" for k, v in x.get("by_model", {}).items()) or "none (rules)"
        out.append(f"| **{m['method']}** {m['description']} | {x['tp']} | {x['fp']} | {x['tn']} | {x['fn']} | "
                   f"{x['precision']:.2f} {ci(x['precision_ci95'])} | {x['recall']:.2f} {ci(x['recall_ci95'])} | "
                   f"{x['f1']:.2f} | {x['llm_calls']} | {x['input_tokens']:,} / {x['output_tokens']:,} | "
                   f"{x['seconds_per_case']} | {models} |")
    muts = sorted({k for m in d["methods"].values() for k in m["per_mutation"]})
    out += ["", "Correct predictions per mutation type:", "",
            "| Mutation | " + " | ".join(d["methods"]) + " |", "|---|" + "---:|" * len(d["methods"])]
    for mu in muts:
        cells = [f"{m['per_mutation'].get(mu, {}).get('correct', 0)}/{m['per_mutation'].get(mu, {}).get('n', 0)}"
                 for m in d["methods"].values()]
        out.append(f"| {mu} | " + " | ".join(cells) + " |")
    r = d["retrieval_comparison"]
    out += ["", f"Retrieval (E2), pool of {r['pool_size']} chunks, vector backend {r['vector_backend']}:", "",
            "| Retriever | Recall@1 | Recall@3 | MRR |", "|---|---:|---:|---:|"]
    for mode, v in r["modes"].items():
        out.append(f"| {mode} | {v['Recall@1']:.2f} | {v['Recall@3']:.2f} | {v['MRR']:.3f} |")
    # Audit recomputed from cases.json so it reflects the current audit rules, not the run-time snapshot
    split_ids = {r["case_id"] for m in d["methods"].values() for r in m["records"]}
    audit = [a for a in AUDIT if a["case_id"] in split_ids]
    if audit:
        flagged = {a["case_id"] for a in audit}
        out += ["", f"Label audit: {len(audit)} drift case(s) in this split need human review: "
                + "; ".join(f"{a['case_id']} ({a['mutation']}: {a['reason']})" for a in audit) + ".", "",
                f"Same runs with those {len(audit)} case(s) left out (secondary view; the table above is the result):",
                "", "| Method | TP | FP | TN | FN | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m in d["methods"].values():
            kept = [r for r in m["records"] if r["case_id"] not in flagged]
            tp = sum(r["label"] == "DRIFT" and r["prediction"] == "DRIFT" for r in kept)
            fp = sum(r["label"] == "NO_DRIFT" and r["prediction"] == "DRIFT" for r in kept)
            tn = sum(r["label"] == "NO_DRIFT" and r["prediction"] == "NO_DRIFT" for r in kept)
            fn = sum(r["label"] == "DRIFT" and r["prediction"] == "NO_DRIFT" for r in kept)
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            out.append(f"| {m['method']} | {tp} | {fp} | {tn} | {fn} | {prec:.2f} | {rec:.2f} | {f1:.2f} |")
    out.append("")
    return out


def main() -> int:
    blocks: list[str] = []
    for provider in ("gemini", "ollama", "gemini_v2", "ollama_v2"):
        path = ROOT / "experiments" / "results" / f"latest_{provider}.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("smoke_test"):
                continue
            blocks += tables(path.name, data)
    if not blocks:
        print("No real results found. Run: docsync evaluate --provider gemini (and/or ollama)")
        return 2
    text = DOC.read_text(encoding="utf-8") if DOC.is_file() else f"# Evaluation\n\n{START}\n{END}\n"
    if START not in text:
        text += f"\n{START}\n{END}\n"
    head, rest = text.split(START, 1)
    tail = rest.split(END, 1)[1] if END in rest else ""
    DOC.write_text(head + START + "\n" + "\n".join(blocks) + "\n" + END + tail, encoding="utf-8")
    print(f"Updated {DOC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
