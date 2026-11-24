"""
Regression tests for the bugs fixed in the production-hardening pass (see CHANGES.md).
Each test names the old behaviour it guards against. All offline: HTTP is mocked, git repos are temporary.
"""

import subprocess
from unittest.mock import MagicMock

import pytest

from docsync.drift.example_check import check_doc_examples
from docsync.drift.judge import judge_drift
from docsync.drift.repair import apply_text_edit, generate_llm_repair, make_repair
from docsync.drift.rule_based import rule_based_check
from docsync.ingest.code_parser import parse_python_source
from docsync.ingest.doc_parser import parse_doc_text
from docsync.llm.base import LLMError, ProviderUnavailableError
from docsync.llm.factory import get_chat_model
from docsync.llm.fake import FakeChatModel
from docsync.llm.gemini import GeminiChatModel, KeyPool
from docsync.models import ChangedSymbol, DocChunk, EvidenceItem
from docsync.report.annotations import build_annotations
from docsync.retrieval.lexical import BM25Retriever


def _changed(old: str, new: str) -> ChangedSymbol:
    o, n = parse_python_source(old)[0], parse_python_source(new)[0]
    return ChangedSymbol(symbol=n, old_code=old, old_symbol=o)


def _chunk(text: str, file: str = "docs/a.md", kind: str = "md_section", start: int = 1) -> DocChunk:
    return DocChunk(id="d", file=file, start_line=start, end_line=start + text.count("\n"), kind=kind, text=text)


# --- LLM layer -------------------------------------------------------------------------------------------------

def test_missing_gemini_key_raises_instead_of_silent_fake(monkeypatch):
    """Old: no key -> FakeChatModel while the report still said gemini."""
    for name in ["GEMINI_API_KEY", "GOOGLE_API_KEY"] + [f"GEMINI_API_KEY_{i}" for i in range(2, 10)]:
        monkeypatch.setenv(name, "")
    with pytest.raises(ProviderUnavailableError):
        get_chat_model("gemini")


def _resp(status, payload=None, text=""):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = payload or {}
    r.text = text
    return r


OK = {"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}],
      "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 4}}


def test_gemini_rotates_key_on_429_and_reports_real_tokens():
    session = MagicMock()
    session.post.side_effect = [_resp(429, text="quota"), _resp(200, OK)]
    pool = KeyPool(["k1", "k2"])
    model = GeminiChatModel("m", pool=pool, session=session)
    out = model.generate("sys", "user", json_mode=True)
    used = [c.kwargs["headers"]["x-goog-api-key"] for c in session.post.call_args_list]
    assert used == ["k1", "k2"]  # second attempt went to the other key
    assert "key=" not in session.post.call_args_list[0].args[0]  # key is never in the URL
    assert (out.input_tokens, out.output_tokens) == (11, 4)
    assert model.usage.calls == 1 and model.usage.input_tokens == 11


def test_gemini_falls_back_to_next_model_on_503():
    session = MagicMock()
    session.post.side_effect = [_resp(503, text="high demand"), _resp(200, OK)]
    model = GeminiChatModel("primary-x", pool=KeyPool(["k1", "k2"]), session=session, fallback_models=["backup-y"])
    out = model.generate("s", "u")
    assert "backup-y" in session.post.call_args_list[1].args[0]
    assert out.model == "backup-y" and model.usage.by_model == {"backup-y": 1}


def test_call_cap_is_enforced():
    model = FakeChatModel(max_calls=1)
    model.complete("s", "u")
    with pytest.raises(LLMError):
        model.complete("s", "u")


def test_provider_error_becomes_model_error_not_match():
    """Old: Ollama/Gemini failures returned a JSON string that could parse as anything."""
    broken = MagicMock()
    broken.complete.side_effect = LLMError("boom")
    cs = _changed("def f(t=1):\n    pass\n", "def f(t=2):\n    pass\n")
    ev = [EvidenceItem(id="E2", kind="new_code", file="a.py", start_line=1, end_line=2, text="x"),
          EvidenceItem(id="D1", kind="doc", file="a.md", start_line=1, end_line=1, text="y")]
    decision, repair = judge_drift(cs, _chunk("t defaults to 1"), ev, broken)
    assert decision.decision == "MODEL_ERROR" and repair is None


def test_llm_repair_has_no_hardcoded_fallback():
    """Old: non-JSON repair reply -> every '30' in the doc replaced by '60'."""
    model = MagicMock()
    model.complete.return_value = "sorry, no json"
    assert generate_llm_repair(_chunk("Retries 30 times, waits 30 s."), [], "r", model) is None


# --- ingest ----------------------------------------------------------------------------------------------------

def test_markdown_heading_inside_code_fence_is_not_a_section():
    md = "# Title\ntext\n```python\n# a comment, not a heading\nx = 1\n```\n## Next\nmore\n"
    chunks = parse_doc_text(md, "a.md")
    assert [c.start_line for c in chunks] == [1, 7]
    assert "x = 1" in chunks[0].code_blocks[0]


def test_rst_sections_and_doctest_examples():
    rst = "Guide\n=====\n\nIntro.\n\nUsage\n-----\n\n>>> connect(port=1)\n"
    chunks = parse_doc_text(rst, "g.rst")
    assert [c.kind for c in chunks] == ["rst_section", "rst_section"]
    assert chunks[1].code_blocks == ["connect(port=1)"]


# --- rules -----------------------------------------------------------------------------------------------------

def test_rule_detects_renamed_parameter_and_proposes_rename():
    cs = _changed("def f(retries=3):\n    pass\n", "def f(max_retries=3):\n    pass\n")
    dec, rep = rule_based_check(cs, _chunk("`retries` sets how often to retry."))
    assert dec.decision == "DRIFT" and "max_retries" in rep.new_text


def test_rule_detects_changed_exception():
    cs = _changed("def f(x):\n    raise ValueError('x')\n", "def f(x):\n    raise KeyError('x')\n")
    dec, rep = rule_based_check(cs, _chunk("`f` raises ValueError when x is bad."))
    assert dec.decision == "DRIFT" and rep.new_text == "`f` raises KeyError when x is bad."


def test_rules_ignore_docs_about_other_functions():
    """Found by the real Gemini run: a lone 'defaults to X' in another function's doc was flagged."""
    cs = _changed("def fetch(timeout=30):\n    pass\n", "def fetch(timeout=30):\n    x = 1\n")
    dec, _ = rule_based_check(cs, _chunk("`send` sets max-age; it defaults to 3600 seconds."))
    assert dec.decision == "MATCH"
    renamed = _changed("def g(default=True):\n    pass\n", "def g(fallback=True):\n    pass\n")
    dec, _ = rule_based_check(renamed, _chunk("Responses default to HTTP status 200."))
    assert dec.decision == "MATCH"


def test_rule_reads_google_style_docstring_args_line():
    cs = _changed("def f(timeout=30):\n    pass\n", "def f(timeout=60):\n    pass\n")
    doc = _chunk("Args:\n    timeout: Seconds to wait. Defaults to 30.", kind="docstring")
    dec, rep = rule_based_check(cs, doc)
    assert dec.decision == "DRIFT" and "Defaults to 60." in rep.new_text  # punctuation kept


def test_rule_ignores_unrelated_default_sentence():
    cs = _changed("def f(a, timeout=30, retries=3):\n    pass\n", "def f(a, timeout=60, retries=3):\n    pass\n")
    dec, _ = rule_based_check(cs, _chunk("The cache defaults to 30 entries."))
    assert dec.decision == "MATCH"


# --- repairs and patches ---------------------------------------------------------------------------------------

def test_repair_patch_applies_with_git(tmp_path):
    """Old: chunk-relative pseudo-diffs that `git apply` always rejected."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    doc = tmp_path / "docs" / "a.md"
    doc.parent.mkdir()
    doc.write_text("# A\n\nThe timeout defaults to 30 seconds.\n\n## B\nother\n", encoding="utf-8", newline="\n")
    chunk = parse_doc_text(doc.read_text(encoding="utf-8"), "docs/a.md")[0]
    rep = make_repair(chunk, chunk.text.replace("30", "60"), ["E2", "D1"], repo_path=str(tmp_path))
    assert rep.file_diff.startswith("--- a/docs/a.md")
    patch = tmp_path / "fix.patch"
    patch.write_text(rep.file_diff, encoding="utf-8", newline="\n")
    subprocess.run(["git", "apply", str(patch)], cwd=tmp_path, check=True)
    assert "defaults to 60 seconds" in doc.read_text(encoding="utf-8")


def test_docstring_repair_only_touches_docstring_lines():
    src = 'def f(timeout=60):\n    """Wait.\n\n    timeout: Defaults to 30.\n    """\n    x = 30\n    return x\n'
    sym = parse_python_source(src, "m.py")[0]
    chunk = DocChunk(id="d", file="m.py", start_line=1, end_line=7, kind="docstring", text=sym.docstring)
    edited = apply_text_edit(src, chunk, sym.docstring.replace("30", "60"))
    assert "Defaults to 60." in edited and "x = 30" in edited  # code line untouched


def test_suspicious_repairs_need_review():
    assert make_repair(_chunk("abc"), "abc", []).needs_review          # unchanged
    assert make_repair(_chunk("abc"), "", []).needs_review             # empty
    assert make_repair(_chunk("abc"), "x" * 50, []).needs_review       # >2x longer


# --- examples, retrieval, annotations --------------------------------------------------------------------------

def test_example_check_flags_removed_keyword_and_knows_builtins():
    symbols = {s.name: s for s in parse_python_source("def fetch_data(url, timeout=60, max_retries=3):\n    pass\n")}
    chunk = _chunk("x", start=1).model_copy(update={"code_blocks": [
        "from client import fetch_data\nprint(len(fetch_data('u', retries=5)))"]})
    (check,) = check_doc_examples(chunk, symbols)
    assert check.status == "WARN" and "retries" in check.details[0]
    assert "print" not in check.unknown_names and "len" not in check.unknown_names


def test_bm25_does_not_return_unrelated_chunks():
    a, b = _chunk("timeout defaults to 30"), _chunk("authentication guide").model_copy(update={"id": "b"})
    assert [c.id for c, _ in BM25Retriever([a, b]).search("timeout", 5)] == ["d"]


def test_annotations_point_at_drifted_doc_lines(tmp_path):
    from docsync.pipeline import run_check

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.name", "t")
    git("config", "user.email", "t@t")
    (tmp_path / "m.py").write_text("def f(port=80):\n    return port\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# M\n`f` uses port, which defaults to 80.\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-qm", "c0")
    (tmp_path / "m.py").write_text("def f(port=8080):\n    return port\n", encoding="utf-8")
    git("commit", "-qam", "c1")
    result = run_check(str(tmp_path), "HEAD~1", "HEAD", {}, mode="fast")
    lines = build_annotations(result)
    assert any(line.startswith("::warning file=README.md,line=1") for line in lines)


# --- benchmark integrity (found by inspecting the real Gemini run) ---------------------------------------------

def test_constant_mutation_never_edits_the_docstring():
    from docsync.eval.mutations import mutate_constant

    code = 'def r(code=None):\n    """Defaults to 200 OK."""\n    status = code or 200\n    return status\n'
    new = mutate_constant(code, "200", "204")
    assert '"""Defaults to 200 OK."""' in new and "code or 204" in new


def test_label_audit_flags_docstring_only_drift_case():
    from docsync.eval.benchmark_gen import BenchmarkCase
    from docsync.eval.run_experiment import audit_labels

    old = 'def r():\n    """Defaults to 200."""\n    return 200\n'
    case = BenchmarkCase(case_id="X", repo="r", symbol_name="r", file="r.py", line_range=(1, 3), old_code=old,
                         new_code=old.replace("Defaults to 200", "Defaults to 204"), gold_doc_file="d.md",
                         gold_doc_lines=(1, 1), gold_doc_text="r returns 200", label="DRIFT",
                         mutation_type="constant_changed")
    (flag,) = audit_labels([case])
    assert flag["reason"].startswith("code unchanged")


# --- independent review findings (each reproduced before the fix) --------------------------------------------

def _repo(tmp_path):
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.name", "t")
    git("config", "user.email", "t@t")
    git("config", "core.autocrlf", "false")
    return git


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def test_unparsable_method_snippet_is_not_treated_as_cosmetic(tmp_path):
    from docsync.ingest.git_changes import get_changed_symbols

    git = _repo(tmp_path)
    src = 'class Q:\n    def run(self, limit=10):\n        """limit defaults to 10."""\n        sql = """\nSELECT 1\n"""\n        return sql\n'
    _write(tmp_path / "q.py", src)
    git("add", "-A")
    git("commit", "-qm", "c0")
    _write(tmp_path / "q.py", src.replace("limit=10", "limit=99"))
    git("commit", "-qam", "c1")
    changed = {c.symbol.name: c for c in get_changed_symbols(str(tmp_path), "HEAD~1", "HEAD")}
    assert changed["Q.run"].contract_changed is True


def test_two_fixes_in_one_file_apply_together(tmp_path):
    from docsync.pipeline import run_check
    from docsync.report.patch import write_or_apply_patch

    git = _repo(tmp_path)
    _write(tmp_path / "m.py", "def alpha(t=30):\n    return t\n\n\ndef beta(t=30):\n    return t\n")
    _write(tmp_path / "README.md", "# M\n## alpha\n`alpha` t defaults to 30.\n## beta\n`beta` t defaults to 30.\n")
    git("add", "-A")
    git("commit", "-qm", "c0")
    _write(tmp_path / "m.py", "def alpha(t=60):\n    return t\n\n\ndef beta(t=60):\n    return t\n")
    git("commit", "-qam", "c1")
    res = run_check(str(tmp_path), "HEAD~1", "HEAD", {}, mode="fast")
    status = write_or_apply_patch(res, str(tmp_path / "fix.patch"), apply=True, repo_path=str(tmp_path))
    assert status["applied"], status
    assert (tmp_path / "README.md").read_text(encoding="utf-8").count("defaults to 60") == 2


def test_diff_of_last_line_without_newline_is_valid():
    from docsync.drift.repair import file_unified_diff

    diff = file_unified_diff("R.md", "# T\n\ntimeout defaults to 30", "# T\n\ntimeout defaults to 60")
    assert "-timeout defaults to 30\n\\ No newline at end of file\n+timeout defaults to 60\n" in diff


def test_markdown_fence_inside_diff_does_not_break_report():
    from docsync.report.markdown_report import code_fence

    assert code_fence(" ```\n-a\n+b") == "````"
    assert code_fence("plain") == "```"


def test_rule_repair_inserts_replacement_literally():
    cs = _changed("def f(sep=','):\n    pass\n", "def f(sep='\\t'):\n    pass\n")
    dec, rep = rule_based_check(cs, _chunk("`f` joins items; sep defaults to ','."))
    assert dec.decision == "DRIFT" and "'\\t'" in rep.new_text and "\t" not in rep.new_text


def test_non_ascii_python_file_is_detected(tmp_path):
    from docsync.ingest.git_changes import get_changed_symbols

    git = _repo(tmp_path)
    _write(tmp_path / "café.py", "def f(x=1):\n    return x\n")
    git("add", "-A")
    git("commit", "-qm", "c0")
    _write(tmp_path / "café.py", "def f(x=2):\n    return x\n")
    git("commit", "-qam", "c1")
    assert [c.symbol.file for c in get_changed_symbols(str(tmp_path), "HEAD~1", "HEAD")] == ["café.py"]


def test_check_from_a_subdirectory_uses_repository_root(tmp_path):
    from docsync.pipeline import run_check

    git = _repo(tmp_path)
    _write(tmp_path / "pkg" / "c.py", 'def f(t=30):\n    """t defaults to 30."""\n    return t\n')
    git("add", "-A")
    git("commit", "-qm", "c0")
    _write(tmp_path / "pkg" / "c.py", 'def f(t=60):\n    """t defaults to 30."""\n    return t\n')
    git("commit", "-qam", "c1")
    res = run_check(str(tmp_path / "pkg"), "HEAD~1", "HEAD", {}, mode="fast")
    files = {it.candidate_doc.file for it in res.items}
    assert files == {"pkg/c.py"} and len(res.items) == 1
