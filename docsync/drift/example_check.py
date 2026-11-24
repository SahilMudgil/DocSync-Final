"""
Documentation example checker. Code is parsed, never executed.
Input: a DocChunk with code blocks, plus the repository's symbols (name -> CodeSymbol).
Output: one ExampleCheck per block: FAIL = syntax error; WARN = calls a project function that no longer exists,
or passes a keyword argument the current signature does not accept; PASS otherwise.
Names that are builtins, imported in the block, or defined in the block are never flagged.
"""

from __future__ import annotations

import ast
import builtins

from docsync.models import CodeSymbol, DocChunk, ExampleCheck

_BUILTINS = set(dir(builtins))


def _defined_names(tree: ast.AST, project_names: set[str]) -> set[str]:
    """Names the block itself defines or imports from outside the project (never flagged)."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Import):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            # `from client import fetch_data` must still be checked against the project's fetch_data
            names.update(a.asname or a.name for a in node.names if (a.name not in project_names or a.asname))
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
    return names


def _accepted_keywords(sym: CodeSymbol) -> set[str] | None:
    """Keyword names the callable accepts, or None if it takes **kwargs (anything goes)."""
    if any(p.kind == "kwarg" for p in sym.params):
        return None
    return {p.name for p in sym.params if p.kind in ("positional", "keyword_only")}


def check_doc_examples(
    doc_chunk: DocChunk, known_symbols: set[str] | dict[str, CodeSymbol] | None = None
) -> list[ExampleCheck]:
    """Validate every Python block in a chunk. known_symbols may be names only or name -> CodeSymbol."""
    symbol_map: dict[str, CodeSymbol] = known_symbols if isinstance(known_symbols, dict) else {}
    # Dict keys may be qualified (file:name); the symbol's own name is what examples call
    known_names = {s.name for s in symbol_map.values()} if symbol_map else set(known_symbols or ())
    short_map = {sym.name.split(".")[-1]: sym for sym in symbol_map.values()}
    known_short = {n.split(".")[-1] for n in known_names}
    results: list[ExampleCheck] = []

    for idx, block in enumerate(doc_chunk.code_blocks, start=1):
        code = block.strip()
        if not code:
            continue
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            results.append(ExampleCheck(doc_id=doc_chunk.id, block_index=idx, syntax_ok=False, status="FAIL",
                                        details=[f"line {exc.lineno}: {exc.msg}"]))
            continue

        local = _defined_names(tree, known_short)
        unknown: list[str] = []
        details: list[str] = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
                continue  # attribute calls (obj.method) cannot be resolved statically without imports
            name = node.func.id
            if name in _BUILTINS or name in local:
                continue
            if known_names and name not in known_short:
                if name not in unknown:
                    unknown.append(name)
                continue
            sym = short_map.get(name)
            accepted = _accepted_keywords(sym) if sym else None
            if accepted is not None:
                for kw in node.keywords:
                    if kw.arg and kw.arg not in accepted:
                        details.append(f"{name}() has no parameter '{kw.arg}' (accepts: {', '.join(sorted(accepted))})")
        if unknown:
            details.insert(0, "unknown project names: " + ", ".join(unknown))
        results.append(ExampleCheck(doc_id=doc_chunk.id, block_index=idx, syntax_ok=True, unknown_names=unknown,
                                    details=details, status="WARN" if details else "PASS"))
    return results
