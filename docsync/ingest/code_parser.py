"""
Python code parser built on the standard-library `ast` module.
Input: a Python file path or source string.
Output: CodeSymbol list (functions, classes, methods as Class.method) with line ranges, signature,
structured parameters/defaults, raised exception names and docstring.
`contract_fingerprint` gives an AST dump without docstrings, so comment/format-only edits compare equal.
"""

from __future__ import annotations

import ast
from pathlib import Path

from docsync.models import CodeSymbol, Param

FuncNode = ast.FunctionDef | ast.AsyncFunctionDef


def to_posix(path: str | Path) -> str:
    return str(path).replace("\\", "/")


def relative_posix(path: Path, repo_root: str | Path | None) -> str:
    if repo_root:
        try:
            return path.resolve().relative_to(Path(repo_root).resolve()).as_posix()
        except ValueError:
            pass
    return to_posix(path)


def parse_python_file(file_path: str, repo_root: str | None = None) -> list[CodeSymbol]:
    """Parse a Python source file into CodeSymbol objects (empty list if unreadable or invalid)."""
    path = Path(file_path)
    if not path.is_file():
        return []
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_python_source(content, relative_posix(path, repo_root))


def parse_python_source(source_code: str, file_name: str = "") -> list[CodeSymbol]:
    """Parse a Python source string into CodeSymbol objects (empty list on syntax error)."""
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return []
    lines = source_code.splitlines()
    file_name = to_posix(file_name)
    symbols: list[CodeSymbol] = []
    for node in tree.body:
        if isinstance(node, FuncNode):
            symbols.append(_function_symbol(node, node.name, "function", file_name, lines))
        elif isinstance(node, ast.ClassDef):
            symbols.append(_class_symbol(node, file_name, lines))
            for item in node.body:
                if isinstance(item, FuncNode):
                    symbols.append(_function_symbol(item, f"{node.name}.{item.name}", "method", file_name, lines))
    return symbols


def _span(node: ast.AST) -> tuple[int, int]:
    # Decorators belong to the symbol: a changed decorator line must map to it
    decorators = getattr(node, "decorator_list", [])
    start = min([d.lineno for d in decorators] + [node.lineno])
    return start, getattr(node, "end_lineno", node.lineno) or node.lineno


def _function_symbol(node: FuncNode, name: str, kind: str, file_name: str, lines: list[str]) -> CodeSymbol:
    start, end = _span(node)
    return CodeSymbol(
        name=name,
        kind=kind,
        file=file_name,
        start_line=start,
        end_line=end,
        signature=build_signature(node),
        code="\n".join(lines[start - 1 : end]),
        docstring=ast.get_docstring(node),
        params=extract_params(node),
        raises=extract_raises(node),
        returns=ast.unparse(node.returns) if node.returns else None,
    )


def _class_symbol(node: ast.ClassDef, file_name: str, lines: list[str]) -> CodeSymbol:
    start, end = _span(node)
    init = next((n for n in node.body if isinstance(n, FuncNode) and n.name == "__init__"), None)
    bases = ", ".join(ast.unparse(b) for b in node.bases)
    return CodeSymbol(
        name=node.name,
        kind="class",
        file=file_name,
        start_line=start,
        end_line=end,
        signature=f"class {node.name}({bases})" if bases else f"class {node.name}",
        code="\n".join(lines[start - 1 : end]),
        docstring=ast.get_docstring(node),
        params=[p for p in extract_params(init) if p.name != "self"] if init else [],
        raises=extract_raises(init) if init else [],
    )


def extract_params(node: FuncNode) -> list[Param]:
    """Parameters in declaration order with annotation and default as source text."""
    a = node.args
    params: list[Param] = []
    positional = a.posonlyargs + a.args
    pos_defaults: list[ast.expr | None] = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    for arg, default in zip(positional, pos_defaults):
        params.append(_param(arg, default, "positional"))
    if a.vararg:
        params.append(_param(a.vararg, None, "vararg"))
    for arg, default in zip(a.kwonlyargs, a.kw_defaults):
        params.append(_param(arg, default, "keyword_only"))
    if a.kwarg:
        params.append(_param(a.kwarg, None, "kwarg"))
    return params


def _param(arg: ast.arg, default: ast.expr | None, kind: str) -> Param:
    return Param(
        name=arg.arg,
        annotation=ast.unparse(arg.annotation) if arg.annotation else None,
        default=ast.unparse(default) if default is not None else None,
        kind=kind,
    )


def extract_raises(node: FuncNode) -> list[str]:
    """Exception class names raised directly in the function body (nested defs excluded)."""
    names: list[str] = []
    stack: list[ast.AST] = list(node.body)
    while stack:
        cur = stack.pop()
        if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(cur, ast.Raise) and cur.exc is not None:
            target = cur.exc.func if isinstance(cur.exc, ast.Call) else cur.exc
            name = ast.unparse(target).split(".")[-1]
            if name and name not in names:
                names.append(name)
        stack.extend(ast.iter_child_nodes(cur))
    return sorted(names)


def build_signature(node: FuncNode) -> str:
    """Normalised one-line signature, e.g. `def fetch(url: str, timeout: int = 30) -> dict`."""
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    parts: list[str] = []
    kw_marker_needed = bool(node.args.kwonlyargs) and node.args.vararg is None
    for p in extract_params(node):
        if p.kind == "keyword_only" and kw_marker_needed:
            parts.append("*")
            kw_marker_needed = False
        stars = {"vararg": "*", "kwarg": "**"}.get(p.kind, "")
        text = f"{stars}{p.name}" + (f": {p.annotation}" if p.annotation else "")
        if p.default is not None:
            text += f" = {p.default}" if p.annotation else f"={p.default}"
        parts.append(text)
    return f"{prefix} {node.name}({', '.join(parts)}){returns}"


def contract_fingerprint(code: str) -> str | None:
    """AST dump of a symbol's code without its docstring; equal fingerprints = no behaviour change."""
    import textwrap

    try:
        tree = ast.parse(textwrap.dedent(code))
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(getattr(body[0], "value", None), ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)
