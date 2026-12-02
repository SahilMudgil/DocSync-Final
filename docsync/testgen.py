"""
Documentation-based AI test generator (`docsync gen-tests`).
Input: a Python source file + repository docs/docstrings + an LLM provider.
Output: a syntax-checked pytest module covering documented contracts, defaults, and exceptions,
with optional execution + line coverage measurement via pytest-cov.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from docsync.config import load_config
from docsync.ingest.code_parser import parse_python_file
from docsync.llm.factory import get_chat_model
from docsync.llm.prompts import TEST_GEN_V1_SYSTEM, TEST_GEN_V1_USER
from docsync.models import CodeSymbol
from docsync.pipeline import build_index

_CODE_FENCE = re.compile(r"^```(?:python|py)?\s*\n(.*?)```\s*$", re.S | re.I)


def _strip_fences(raw: str) -> str:
    text = (raw or "").strip()
    match = _CODE_FENCE.match(text)
    if match:
        return match.group(1).strip() + "\n"
    text = re.sub(r"^```(?:python|py)?\s*\n?", "", text, flags=re.I)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip() + "\n"


def _module_import_path(target: Path, root: Path) -> str:
    rel = target.resolve().relative_to(root.resolve()).with_suffix("")
    parts = [p for p in rel.parts if p != "__init__"]
    return ".".join(parts) if parts else target.stem


def _format_symbols(symbols: list[CodeSymbol], max_chars: int = 5000) -> str:
    blocks: list[str] = []
    for sym in symbols:
        if sym.kind == "class":
            continue
        doc = sym.docstring or "(no docstring)"
        raises = ", ".join(sym.raises) if sym.raises else "none"
        sig_args = ", ".join(
            p.name + ("=" + p.default if p.default is not None else "") for p in sym.params
        )
        blocks.append(
            f"- {sym.name}({sig_args})\n"
            f"  Signature: {sym.signature}\n"
            f"  Raises: {raises}\n"
            f"  Docstring: {doc[:400]}\n"
            f"  Source:\n{sym.code[:700]}"
        )
    text = "\n\n".join(blocks)
    return text[:max_chars] if text else "(no functions parsed)"


def _collect_doc_context(root: Path, symbols: list[CodeSymbol], cfg: dict[str, Any]) -> str:
    names = {s.name.split(".")[-1] for s in symbols}
    index = build_index(str(root), cfg)
    matched: list[str] = []
    for chunk in index.chunks:
        if chunk.kind == "docstring":
            continue
        if names.intersection(chunk.mentioned_symbols) or any(n in chunk.text for n in names):
            matched.append(f"[{chunk.file}:{chunk.start_line}-{chunk.end_line}]\n{chunk.text[:600]}")
        if len(matched) >= 5:
            break
    return "\n\n".join(matched) if matched else "(no external documentation chunks matched)"


def _parse_coverage_pct(output: str) -> float | None:
    match = re.search(r"TOTAL\s+\d+\s+\d+\s+(\d+)%", output)
    if match:
        return float(match.group(1))
    match = re.search(r"(\d+)%\s*$", output, re.M)
    return float(match.group(1)) if match else None


def generate_tests_for_file(
    target_file: str,
    repo_path: str = ".",
    provider: str | None = None,
    model: str | None = None,
    cfg: dict[str, Any] | None = None,
    out_file: str | None = None,
    run_pytest: bool = False,
) -> dict[str, Any]:
    """Generate a pytest suite for `target_file` using its AST contracts and docs."""
    root = Path(repo_path).resolve()
    target = Path(target_file)
    if not target.is_absolute():
        target = (root / target).resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Target Python file not found: {target_file}")

    conf = cfg or load_config()
    symbols = parse_python_file(str(target), str(root))
    if not symbols:
        raise ValueError(f"No functions or classes found in {target}")

    module_path = _module_import_path(target, root)
    symbols_ctx = _format_symbols(symbols)
    docs_ctx = _collect_doc_context(root, symbols, conf)

    chat = get_chat_model(provider=provider, model=model, cfg=conf)
    start = time.perf_counter()
    resp = chat.generate(
        TEST_GEN_V1_SYSTEM,
        TEST_GEN_V1_USER.format(
            module_path=module_path,
            symbols_context=symbols_ctx,
            docs_context=docs_ctx,
        ),
        json_mode=False,
    )
    latency_s = round(time.perf_counter() - start, 2)
    code = _strip_fences(resp.text)

    syntax_ok = True
    syntax_error = ""
    try:
        ast.parse(code)
    except SyntaxError as exc:
        syntax_ok = False
        syntax_error = f"{exc.msg} (line {exc.lineno})"

    out_path = Path(out_file) if out_file else (root / "results" / "generated_tests" / f"test_{target.stem}.py")
    if not out_path.is_absolute():
        out_path = (root / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8")

    pytest_exit: int | None = None
    pytest_output = ""
    coverage_pct: float | None = None
    if run_pytest and syntax_ok:
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            str(out_path),
            f"--cov={module_path}",
            "--cov-report=term",
            "-q",
        ]
        proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=60)
        pytest_exit = proc.returncode
        pytest_output = (proc.stdout + "\n" + proc.stderr).strip()
        coverage_pct = _parse_coverage_pct(pytest_output)

    return {
        "target_file": str(target),
        "module_path": module_path,
        "output_file": str(out_path),
        "symbols_count": sum(1 for s in symbols if s.kind != "class"),
        "syntax_ok": syntax_ok,
        "syntax_error": syntax_error,
        "code": code,
        "model": f"{chat.provider}:{resp.model}",
        "tokens": resp.input_tokens + resp.output_tokens,
        "latency_s": latency_s,
        "pytest_exit_code": pytest_exit,
        "pytest_output": pytest_output,
        "coverage_pct": coverage_pct,
    }
