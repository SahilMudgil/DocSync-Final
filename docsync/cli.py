"""
DocSync command line interface (`docsync <command>` or `python -m docsync.cli <command>`).
Input: command-line arguments; settings from config/default.yaml, .env and the environment.
Output: reports on stdout, JSON/Markdown/patch files on disk, GitHub comments/issues/annotations in CI.
Exit codes: 0 success, 1 drift found with --strict, 2 error (bad SHA, unavailable model, missing file).
"""

from __future__ import annotations

import argparse
import stat
import sys
from pathlib import Path

from docsync import __version__
from docsync.config import load_config
from docsync.ingest.git_changes import GitError
from docsync.llm.base import LLMError
from docsync.models import RunResult
from docsync.pipeline import run_check, run_scan

PROVIDERS = ["gemini", "ollama", "fake"]


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _load_result(path: str) -> RunResult:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"result file not found: {path}")
    return RunResult.model_validate_json(p.read_text(encoding="utf-8"))


def save_result(result: RunResult, out_dir: str | Path) -> tuple[Path, Path]:
    """Write run_<id>.json/.md plus latest.json/.md; returns the JSON and Markdown paths."""
    from docsync.report.markdown_report import generate_markdown_report

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data, md = result.model_dump_json(indent=2), generate_markdown_report(result)
    json_path, md_path = out / f"{result.kind}_{result.run_id}.json", out / f"{result.kind}_{result.run_id}.md"
    for path, text in ((json_path, data), (md_path, md), (out / "latest.json", data), (out / "latest.md", md)):
        path.write_text(text, encoding="utf-8")
    return json_path, md_path


def _overrides(args: argparse.Namespace) -> dict:
    llm: dict = {}
    if getattr(args, "provider", None):
        llm["provider"] = args.provider
    if getattr(args, "model", None):
        if not getattr(args, "provider", None):
            raise ValueError("--model needs --provider (gemini or ollama)")
        llm["models"] = {args.provider: args.model}
    return {"llm": llm} if llm else {}


def cmd_check(args: argparse.Namespace) -> int:
    from docsync.report.markdown_report import generate_markdown_report

    cfg = load_config(args.config, _overrides(args))
    result = run_check(args.repo, args.base, args.head, cfg, mode=args.mode,
                       progress=None if args.quiet else lambda m, _f: print(f"  · {m}", file=sys.stderr))
    json_path, md_path = save_result(result, args.out)
    print(generate_markdown_report(result))
    print(f"\n[DocSync] Saved {json_path} and {md_path}", file=sys.stderr)
    threshold = cfg.get("ci", {}).get("strict_min_confidence", 0.8)
    if args.strict and any(it.decision.decision == "MODEL_ERROR" for it in result.items):
        print("[DocSync] --strict: some doc sections were not judged (model errors); failing.", file=sys.stderr)
        return 2
    if args.strict and any(it.decision.decision == "DRIFT" and it.decision.confidence >= threshold
                           for it in result.items):
        return 1
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    from docsync.pipeline import health_summary
    from docsync.report.markdown_report import generate_markdown_report

    cfg = load_config(args.config, _overrides(args))
    result = run_scan(args.repo, cfg, mode=args.mode, limit=args.limit)
    json_path, _ = save_result(result, args.out)
    summary = health_summary(result)
    print(generate_markdown_report(result))
    score = summary["health_score"]
    print(f"\n[DocSync] Documentation health: {score if score is not None else 'n/a'}/100 "
          f"({summary['counts']['DRIFT']} drift in {summary['pairs']} doc sections). Saved {json_path}", file=sys.stderr)
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    from docsync.pipeline import build_index
    from docsync.rag.qa_bot import create_qa_bot

    cfg = load_config(args.config, _overrides(args))
    index = build_index(args.repo, cfg)
    rag_engine = getattr(args, "rag_engine", "custom")
    vectors = None if rag_engine == "langchain" else index.vectors
    bot = create_qa_bot(
        index.chunks,
        provider=cfg["llm"]["provider"],
        cfg=cfg,
        vectors=vectors,
        rag_engine=rag_engine,
    )
    resp = bot.answer_query(args.query)
    print(f"\n{resp['answer']}\n\nSources:")
    for c in resp["citations"]:
        print(f"  - {c['file']}:{c['lines']}")
    print(f"\n({resp['model']}, rag={rag_engine}, {resp.get('latency_s', 0)} s)", file=sys.stderr)
    return 0


def cmd_gen_tests(args: argparse.Namespace) -> int:
    from docsync.testgen import generate_tests_for_file

    cfg = load_config(args.config, _overrides(args))
    res = generate_tests_for_file(
        args.target,
        repo_path=args.repo,
        provider=cfg["llm"]["provider"],
        cfg=cfg,
        out_file=args.out,
        run_pytest=args.run,
    )
    print(f"[DocSync] Generated {res['output_file']} ({res['symbols_count']} symbols, syntax_ok={res['syntax_ok']})")
    if not res["syntax_ok"]:
        print(f"[DocSync] Syntax error: {res['syntax_error']}", file=sys.stderr)
        return 2
    if res["pytest_exit_code"] is not None:
        cov = f", coverage={res['coverage_pct']:.0f}%" if res["coverage_pct"] is not None else ""
        print(f"[DocSync] pytest exit={res['pytest_exit_code']}{cov}")
        if res["pytest_output"]:
            print(res["pytest_output"])
        return 0 if res["pytest_exit_code"] == 0 else 1
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from docsync.report.markdown_report import generate_markdown_report

    print(generate_markdown_report(_load_result(args.input)))
    return 0


def cmd_comment(args: argparse.Namespace) -> int:
    from docsync.report.github_comment import post_or_update_pr_comment

    res = post_or_update_pr_comment(_load_result(args.input), pr_number=args.pr, repo=args.repo, dry_run=args.dry_run)
    return 2 if res.get("status") == "error" else 0


def cmd_annotate(args: argparse.Namespace) -> int:
    from docsync.report.annotations import build_annotations

    for line in build_annotations(_load_result(args.input), level=args.level):
        print(line)
    return 0


def cmd_open_issue(args: argparse.Namespace) -> int:
    from docsync.report.github_issue import open_sweep_issues

    open_sweep_issues(_load_result(args.input), label=args.label, min_confidence=args.min_confidence,
                      dry_run=args.dry_run)
    return 0


def cmd_suggest(args: argparse.Namespace) -> int:
    from docsync.report.patch import print_suggested_diffs

    print_suggested_diffs(_load_result(args.input))
    return 0


def cmd_apply_patch(args: argparse.Namespace) -> int:
    from docsync.report.patch import write_or_apply_patch

    status = write_or_apply_patch(_load_result(args.input), args.out, apply=args.apply, repo_path=args.repo)
    return 2 if status.get("error") else 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from docsync.eval.run_experiment import run_experiment_suite

    cfg_path = "experiments/configs/smoke.yaml" if args.smoke else args.config
    res = run_experiment_suite(cfg_path, provider=args.provider, model=args.model, split=args.split,
                               prompt=args.prompt)
    print(res["md_path"].read_text(encoding="utf-8"))
    print(f"\n[DocSync] JSON: {res['json_path']}\n[DocSync] Report: {res['md_path']}", file=sys.stderr)
    return 0


def cmd_prompt_lab(args: argparse.Namespace) -> int:
    from docsync.eval.prompt_lab import run_prompt_lab

    res = run_prompt_lab(provider=args.provider, model_name=args.model, out_dir=args.out)
    print(res["md_path"].read_text(encoding="utf-8"))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    """Show what can run on this machine: models, keys (count only), embeddings, git."""
    import shutil

    from docsync.llm.factory import provider_status
    from docsync.retrieval.embeddings import dense_available

    cfg = load_config(args.config)
    status = provider_status(cfg)
    g, o = status["gemini"], status["ollama"]
    rows = [
        ("git", bool(shutil.which("git")), shutil.which("git") or "not found"),
        ("gemini", g["available"], f"{g['keys']} key(s), model {g['model']}"),
        ("ollama", o["available"], f"{o['url']} · {'reachable' if o['reachable'] else 'not running'} · "
                                   f"model {o['model']} {'pulled' if o['model'] in o['models'] else 'NOT pulled'}"),
        ("dense embeddings", dense_available(), cfg["retrieval"]["embedding_model"]),
    ]
    print(f"DocSync {__version__} · default provider: {cfg['llm']['provider']}")
    for name, ok, detail in rows:
        print(f"  [{'ok' if ok else '--'}] {name:<17} {detail}")
    return 0 if g["available"] or o["available"] else 2


HOOK = """#!/bin/sh
# Installed by `docsync install-hook`: warn about documentation drift before pushing.
upstream=$(git rev-parse --abbrev-ref --symbolic-full-name @{u} 2>/dev/null) || upstream=HEAD~1
python -m docsync.cli check --repo . --base "$(git merge-base "$upstream" HEAD)" --head HEAD --mode fast --quiet --out .docsync_cache/hook >/dev/null
python -m docsync.cli annotate --input .docsync_cache/hook/latest.json | sed 's/^::warning /DocSync: /'
exit 0
"""


def cmd_install_hook(args: argparse.Namespace) -> int:
    hooks = Path(args.repo) / ".git" / "hooks"
    if not hooks.is_dir():
        raise FileNotFoundError(f"{args.repo} is not a git repository")
    hook = hooks / "pre-push"
    if hook.exists() and "docsync" not in hook.read_text(encoding="utf-8", errors="ignore") and not args.force:
        print(f"[DocSync] {hook} already exists; use --force to replace it.", file=sys.stderr)
        return 2
    hook.write_text(HOOK, encoding="utf-8", newline="\n")
    hook.chmod(hook.stat().st_mode | stat.S_IEXEC)
    print(f"[DocSync] Installed pre-push hook at {hook} (fast mode, never blocks a push).")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from docsync.demo import run_demo

    run_demo(mode=args.mode, provider=args.provider, out_dir=args.out)
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    from docsync.watch import watch_repository

    cfg = load_config(args.config, _overrides(args))
    res = watch_repository(
        repo_path=args.repo,
        cfg=cfg,
        mode=args.mode,
        interval_s=args.interval,
        include_services=not args.no_services,
        once=args.once,
    )
    if args.once and res.get("health"):
        h = res["health"]
        print(f"[DocSync Watchdog] overall={h['overall_status']} ({h['default_provider']})")
        for svc in h["services"]:
            lat = f"{svc['latency_ms']} ms" if svc["latency_ms"] is not None else "—"
            print(f"  [{svc['status']:<12}] {svc['service']:<20} {lat:<10} {svc['detail']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docsync", description="Detect and repair documentation drift in Python repositories.")
    parser.add_argument("--version", action="version", version=f"docsync {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser, model: bool = True) -> None:
        p.add_argument("--config", default=None, help="YAML config (default: config/default.yaml)")
        if model:
            p.add_argument("--provider", choices=PROVIDERS, help="LLM provider for full mode")
            p.add_argument("--model", help="Model name for that provider")

    p = sub.add_parser("check", help="Check docs affected by the changes between two commits")
    p.add_argument("--repo", default=".")
    p.add_argument("--base", required=True, help="Base commit/branch (e.g. main or HEAD~1)")
    p.add_argument("--head", default="HEAD")
    p.add_argument("--mode", choices=["fast", "full"], default="fast", help="fast = rule engine, full = LLM judge")
    p.add_argument("--out", default="results")
    p.add_argument("--strict", action="store_true", help="Exit 1 when high-confidence drift is found")
    p.add_argument("--quiet", action="store_true")
    common(p)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("scan", help="Audit every documented function in the working tree (doc health score)")
    p.add_argument("--repo", default=".")
    p.add_argument("--mode", choices=["fast", "full"], default="fast")
    p.add_argument("--limit", type=int, default=None, help="Check at most N functions")
    p.add_argument("--out", default="results")
    common(p)
    p.set_defaults(func=cmd_scan)

    p = sub.add_parser("ask", help="Ask a question about the repository (RAG with citations)")
    p.add_argument("query")
    p.add_argument("--repo", default=".")
    p.add_argument("--rag-engine", choices=["custom", "langchain"], default="custom",
                   help="custom = BM25 + FAISS/TF-IDF RRF; langchain = LangChain LCEL + ChromaDB")
    common(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("gen-tests", help="Generate pytest tests from Python code and documentation")
    p.add_argument("target", help="Target Python file (relative to --repo or absolute)")
    p.add_argument("--repo", default=".")
    p.add_argument("--out", default=None, help="Output test file path")
    p.add_argument("--run", action="store_true", help="Run generated tests with pytest-cov")
    common(p)
    p.set_defaults(func=cmd_gen_tests)

    for name, func, helptext in (("report", cmd_report, "Render a saved result as Markdown"),
                                 ("suggest", cmd_suggest, "Print proposed documentation fixes")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--input", required=True)
        p.set_defaults(func=func)

    p = sub.add_parser("comment", help="Post or update the DocSync PR comment")
    p.add_argument("--input", required=True)
    p.add_argument("--pr", type=int)
    p.add_argument("--repo", help="owner/name (default: $GITHUB_REPOSITORY)")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_comment)

    p = sub.add_parser("annotate", help="Print GitHub Actions annotations for drifted doc lines")
    p.add_argument("--input", required=True)
    p.add_argument("--level", choices=["notice", "warning", "error"], default="warning")
    p.set_defaults(func=cmd_annotate)

    p = sub.add_parser("open-issue", help="Open Sweep-labelled issues for high-confidence drift (with loop guards)")
    p.add_argument("--input", required=True)
    p.add_argument("--label", default="sweep")
    p.add_argument("--min-confidence", type=float, default=0.8)
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(func=cmd_open_issue)

    p = sub.add_parser("apply-patch", help="Write proposed fixes as a git patch; --apply applies it")
    p.add_argument("--input", required=True)
    p.add_argument("--out", default="results/docsync_fix.patch")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--repo", default=".")
    p.set_defaults(func=cmd_apply_patch)

    p = sub.add_parser("evaluate", help="Run the benchmark experiments (E1 methods, E2 retrieval)")
    p.add_argument("--config", default="experiments/configs/default.yaml")
    p.add_argument("--smoke", action="store_true", help="6-case plumbing check with the scripted test model")
    p.add_argument("--provider", choices=PROVIDERS)
    p.add_argument("--model")
    p.add_argument("--split", choices=["dev", "test", "all"])
    p.add_argument("--prompt", choices=["V1", "V2"], help="Judge prompt version (V2 = claim-by-claim)")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("prompt-lab", help="Prompt engineering lab: docstring V1 vs V2, refactor, explain")
    p.add_argument("--provider", choices=PROVIDERS, default="gemini")
    p.add_argument("--model")
    p.add_argument("--out", default="experiments/results")
    p.set_defaults(func=cmd_prompt_lab)

    p = sub.add_parser("doctor", help="Check models, keys, Ollama and embeddings on this machine")
    p.add_argument("--config", default=None)
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("install-hook", help="Install a git pre-push hook that warns about doc drift")
    p.add_argument("--repo", default=".")
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_install_hook)

    p = sub.add_parser("demo", help="Build a sample repo, make 3 commits and check them (before/after demo)")
    p.add_argument("--mode", choices=["fast", "full"], default="fast")
    p.add_argument("--provider", choices=PROVIDERS)
    p.add_argument("--out", default="demo_output")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("watch", help="Monitor repo file changes and service health with Watchdog")
    p.add_argument("--repo", default=".")
    p.add_argument("--mode", choices=["fast", "full"], default="fast")
    p.add_argument("--interval", type=float, default=15.0, help="Service health probe interval in seconds")
    p.add_argument("--once", action="store_true", help="Run one service health probe and exit")
    p.add_argument("--no-services", action="store_true", help="Skip service health probes")
    common(p)
    p.set_defaults(func=cmd_watch)
    return parser


def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (GitError, LLMError, FileNotFoundError, ValueError) as exc:
        print(f"[DocSync] error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())

