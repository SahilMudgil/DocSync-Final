"""
Rule-based drift checker (method M1 and `fast` mode). No model, no network, deterministic.
Input: a ChangedSymbol (old and new AST facts) and one DocChunk.
Output: (DriftDecision, RepairSuggestion | None). Rules:
  R1 default changed  - the doc states the old default ("timeout defaults to 30") but the code now says 60
  R2 param removed    - the doc names a parameter that no longer exists (renames get a template fix)
  R3 exception changed- the doc names an exception the function no longer raises
  R4 symbol deleted   - the doc still describes a function that was removed
A template repair is proposed only when the stale literal can be replaced unambiguously.
"""

from __future__ import annotations

import re

from docsync.drift.repair import make_repair
from docsync.ingest.code_parser import parse_python_source
from docsync.models import ChangedSymbol, CodeSymbol, DocChunk, DriftDecision, RepairSuggestion  # noqa: F401

# A stated default: a literal (number, quoted string, True/False/None) or a `code` identifier.
# Bare words are not values ("default to HTTP status 200" must not read HTTP as the default).
_LITERAL = r"'[^']*'|\"[^\"]*\"|-?\d+(?:\.\d+)?|True|False|None"
_DEFAULT_PHRASES = (
    rf"default(?:s|ing)?\s+(?:value\s+)?(?:to|is|of|=|:)\s+(?:a\s+|an\s+|the\s+)?(?:({_LITERAL})|`([A-Za-z_][\w.]*)`)",
    rf"\(default(?:s)?(?:\s*[:=]|\s+is)?\s*(?:({_LITERAL})|`([A-Za-z_][\w.]*)`)\)",
)


def _norm(value: str | None) -> str:
    return (value or "").strip().strip("`").strip("'\"").rstrip(".").lower()


def _facts(code: str | None, fallback: CodeSymbol | None) -> CodeSymbol | None:
    """Structured facts for a code snippet (uses parsed params when the symbol already has them)."""
    if fallback is not None and (fallback.params or fallback.raises):
        return fallback
    if code:
        parsed = parse_python_source(code)
        if parsed:
            return parsed[0]
    if fallback is not None and fallback.signature.startswith(("def ", "async def ")):
        parsed = parse_python_source(fallback.signature.rstrip(":") + ":\n    pass\n")
        if parsed:
            return parsed[0]
    return fallback


def _word(name: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w.]){re.escape(name)}(?![\w])")


def _named(doc: str, name: str, about_symbol: bool) -> bool:
    """The doc refers to this parameter/exception: as a plain word in a doc about the function, or explicitly."""
    if about_symbol:
        return bool(_word(name).search(doc))
    explicit = rf"`{re.escape(name)}`|:param\s+(?:\w+\s+)?{re.escape(name)}:|:raises?\s+{re.escape(name)}:"
    return bool(re.search(explicit, doc))


def _stated_default(doc: str, param: str, only_param: bool) -> re.Match[str] | None:
    """Find a default-value statement tied to this parameter (same sentence, close to its name)."""
    # Google/NumPy docstring entry: "timeout (int): Seconds to wait. Defaults to 30." lives on one line
    for phrase in _DEFAULT_PHRASES:
        entry = rf"^[ \t]*(?::param\s+(?:\w+\s+)?)?\**{re.escape(param)}\**\s*(?:\([^)\n]*\))?\s*:[^\n]*?{phrase}"
        m = re.compile(entry, re.I | re.M).search(doc)
        if m:
            return m
    for phrase in _DEFAULT_PHRASES:
        near = re.compile(rf"\b{re.escape(param)}\b[^.\n]{{0,60}}?{phrase}", re.I)
        m = near.search(doc)
        if m:
            return m
        before = re.compile(rf"{phrase}[^.\n]{{0,30}}?\b{re.escape(param)}\b", re.I)
        m = before.search(doc)
        if m:
            return m
    if only_param:  # a sentence that states one default for a function with one defaulted parameter
        for phrase in _DEFAULT_PHRASES:
            m = re.compile(phrase, re.I).search(doc)
            if m:
                return m
    return None


def rule_based_check(
    changed_symbol: ChangedSymbol, doc_chunk: DocChunk
) -> tuple[DriftDecision, RepairSuggestion | None]:
    sym = changed_symbol.symbol
    doc = doc_chunk.text
    short = sym.name.split(".")[-1]

    if changed_symbol.change_type == "deleted":
        if _word(short).search(doc):
            removed = DriftDecision(decision="DRIFT", confidence=0.9, source="rules", evidence_ids=["E1", "D1"],
                                    reason=f"`{sym.name}` was removed but D1 still documents it.",
                                    repair_needed=True)
            return removed, None
        return _match("Removed symbol is not mentioned in this chunk.")

    new = _facts(sym.code, sym) or sym
    old = _facts(changed_symbol.old_code, changed_symbol.old_symbol)
    findings: list[str] = []
    # (stale text, replacement, replace every occurrence?) - names are renamed everywhere in a doc about
    # this function (prose and code examples); a stated value is replaced only where it was found
    edits: list[tuple[str, str, bool]] = []

    # Is D1 about this function at all? (names it, or is its own docstring)
    about_symbol = bool(
        _word(short).search(doc) or short in doc_chunk.mentioned_symbols or sym.name in doc_chunk.mentioned_symbols
        or (doc_chunk.kind == "docstring" and doc_chunk.file == sym.file
            and sym.start_line <= doc_chunk.start_line <= sym.end_line)
    )

    # R1 default values
    defaulted = [p for p in new.params if p.default is not None]
    for p in defaulted:
        # A default stated without the parameter's name only counts in a doc that is about this function
        m = _stated_default(doc, p.name, only_param=len(defaulted) == 1 and about_symbol)
        if m is None:
            continue
        stated = next(g for g in m.groups() if g)
        if _norm(stated) != _norm(p.default):
            findings.append(f"`{p.name}` defaults to {p.default} in the code, but D1 says {stated}.")
            snippet = m.group(0)
            fresh_value = p.default if stated[0] in "'\"" else p.default.strip("'\"")
            # The stated value is the last thing the pattern matched, so replace from the right
            head, _, tail = snippet.rpartition(stated)
            edits.append((snippet, head + fresh_value + tail, False))

    # R2 parameters that disappeared (renamed or removed) but are still named in the doc
    if old is not None:
        new_names = {p.name for p in new.params}
        removed = [p for p in old.params if p.name not in new_names and p.name not in ("self", "cls")]
        added = [p for p in new.params if p.name not in {q.name for q in old.params}]
        for p in removed:
            if _named(doc, p.name, about_symbol):
                if len(removed) == 1 and len(added) == 1:
                    findings.append(f"Parameter `{p.name}` was renamed to `{added[0].name}`; "
                                    "D1 still uses the old name.")
                    edits.append((p.name, added[0].name, about_symbol))
                else:
                    findings.append(f"Parameter `{p.name}` no longer exists; D1 still documents it.")

        # R3 exceptions no longer raised
        gone = [e for e in old.raises if e not in new.raises]
        new_only = [e for e in new.raises if e not in old.raises]
        for exc in gone:
            if _named(doc, exc, about_symbol):
                if len(gone) == 1 and len(new_only) == 1:
                    findings.append(f"`{short}` now raises {new_only[0]} instead of {exc}; D1 still says {exc}.")
                    edits.append((exc, new_only[0], about_symbol))
                else:
                    findings.append(f"`{short}` no longer raises {exc}; D1 still says it does.")

    if not findings:
        return _match("No stated default, parameter or exception in D1 contradicts the new code.")

    decision = DriftDecision(decision="DRIFT", confidence=1.0 if edits else 0.9, source="rules",
                             reason=" ".join(findings), evidence_ids=["E2", "D1"], repair_needed=True)
    new_text = doc
    for stale, fresh, everywhere in edits:
        pattern = _word(stale) if re.fullmatch(r"\w+", stale) else re.compile(re.escape(stale))
        hits = len(pattern.findall(new_text))
        # Otherwise only text that occurs exactly once is replaced; anything else is left to a human
        if hits and (everywhere or hits == 1):
            # Replacement is literal text, never a regex template ('\t' in a default must stay two characters)
            new_text = pattern.sub(lambda _m, text=fresh: text, new_text, count=0 if everywhere else 1)
    repair = None
    if new_text != doc:
        # Display diff of the chunk; the pipeline turns it into a file-level patch with make_repair(repo_path=...)
        repair = make_repair(doc_chunk, new_text, ["E2", "D1"], "template repair from AST facts")
    return decision, repair


def _match(reason: str) -> tuple[DriftDecision, None]:
    return DriftDecision(decision="MATCH", confidence=0.8, reason=reason, evidence_ids=["E2", "D1"],
                         source="rules"), None
