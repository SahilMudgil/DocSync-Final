"""
Documentation parser for Markdown, reStructuredText and Python docstrings.
Input: a .md/.rst file (or CodeSymbols for docstrings).
Output: DocChunk list split at headings, with exact line ranges, mentioned symbols and Python code examples
(fenced blocks, `.. code-block:: python`, `>>>` doctests). Headings inside code fences are ignored and long
sections are split at paragraph boundaries so each chunk stays under analysis.chunk_max_chars.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

from docsync.ingest.code_parser import relative_posix
from docsync.models import CodeSymbol, DocChunk

_FENCE = re.compile(r"^\s*(```|~~~)")
_MD_HEADING = re.compile(r"^#{1,6}\s+\S")
_RST_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")
_BACKTICK = re.compile(r"`{1,2}([A-Za-z_][\w.]*)(?:\(\))?`{1,2}")
_RST_ROLE = re.compile(r":(?:func|meth|class|attr|obj|py:\w+):`~?([\w.]+)`")
_FENCED_PY = re.compile(r"^\s*(?:```|~~~)\s*(?:python|py|python3)?\s*\n(.*?)^\s*(?:```|~~~)", re.S | re.M)
_RST_CODE = re.compile(
    r"^\.\.\s+(?:code-block|code|sourcecode)::\s*(?:python|py)?\s*\n((?:[ \t]*\n|[ \t]+.*\n?)+)", re.M)
_DOCTEST = re.compile(r"^\s*>>> ?(.*)$", re.M)


def parse_doc_file(file_path: str, repo_root: str | None = None, max_chars: int = 1500) -> list[DocChunk]:
    """Split a Markdown or reStructuredText file into heading-scoped chunks."""
    path = Path(file_path)
    if not path.is_file():
        return []
    try:
        content = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return parse_doc_text(content, relative_posix(path, repo_root), max_chars=max_chars)


def parse_doc_text(content: str, rel_file: str, max_chars: int = 1500) -> list[DocChunk]:
    """Chunk documentation text that belongs to rel_file."""
    is_rst = rel_file.lower().endswith(".rst")
    kind = "rst_section" if is_rst else "md_section"
    lines = content.splitlines()
    starts = _section_starts(lines, is_rst)
    chunks: list[DocChunk] = []
    for idx, start in enumerate(starts):
        end = (starts[idx + 1] - 1) if idx + 1 < len(starts) else len(lines)
        for s, e in _split_long(lines, start, end, max_chars):
            text = "\n".join(lines[s - 1 : e]).strip()
            if text:
                chunks.append(_make_chunk(f"{rel_file}#L{s}", rel_file, s, e, text, kind))
    return chunks


def _section_starts(lines: list[str], is_rst: bool) -> list[int]:
    """1-based line numbers where a section begins (always includes line 1)."""
    starts = [1]
    in_fence = False
    for i, line in enumerate(lines, start=1):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if not is_rst and _MD_HEADING.match(line) and i > 1:
            starts.append(i)
        elif is_rst and i >= 2 and _RST_UNDERLINE.match(line) and lines[i - 2].strip():
            title_line = i - 1
            # Over-and-under titles start one line earlier
            if i >= 3 and _RST_UNDERLINE.match(lines[i - 3]):
                title_line = i - 2
            if title_line > 1:
                starts.append(title_line)
    return sorted(set(starts))


def _split_long(lines: list[str], start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Split [start, end] at blank lines so no piece exceeds max_chars (fences are never split)."""
    pieces: list[tuple[int, int]] = []
    cur_start, size, in_fence = start, 0, False
    for i in range(start, end + 1):
        line = lines[i - 1]
        if _FENCE.match(line):
            in_fence = not in_fence
        size += len(line) + 1
        if size >= max_chars and not in_fence and not line.strip() and i > cur_start:
            pieces.append((cur_start, i))
            cur_start, size = i + 1, 0
    if cur_start <= end:
        pieces.append((cur_start, end))
    return pieces


def extract_code_blocks(text: str) -> list[str]:
    """Python examples: fenced blocks, RST code-blocks and consecutive >>> doctest lines."""
    blocks = [b for b in _FENCED_PY.findall(text) if b.strip()]
    blocks += [textwrap.dedent(b) for b in _RST_CODE.findall(text) if b.strip()]
    doctest_lines = _DOCTEST.findall(text)
    if doctest_lines:
        blocks.append("\n".join(doctest_lines))
    return blocks


def mentioned_symbols(text: str) -> list[str]:
    names = set(_BACKTICK.findall(text)) | set(_RST_ROLE.findall(text))
    return sorted(n.rstrip(".") for n in names)


def _make_chunk(chunk_id: str, file: str, start: int, end: int, text: str, kind: str) -> DocChunk:
    return DocChunk(
        id=chunk_id, file=file, start_line=start, end_line=end, kind=kind, text=text,
        mentioned_symbols=mentioned_symbols(text), code_blocks=extract_code_blocks(text),
    )


def extract_docstring_chunks(symbols: list[CodeSymbol]) -> list[DocChunk]:
    """One DocChunk per symbol docstring (this is where most drift lives)."""
    chunks: list[DocChunk] = []
    for sym in symbols:
        if sym.docstring and sym.docstring.strip():
            text = sym.docstring.strip()
            chunks.append(DocChunk(
                id=f"docstring:{sym.file}:{sym.name}", file=sym.file, start_line=sym.start_line,
                end_line=sym.end_line, kind="docstring", text=text,
                mentioned_symbols=sorted({sym.name, *mentioned_symbols(text)}),
                code_blocks=extract_code_blocks(text),
            ))
    return chunks
