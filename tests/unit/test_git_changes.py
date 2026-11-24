"""
Git change detection: diff parsing, ignored paths, AST-equivalent edits, deleted symbols and git errors.
Uses real temporary git repositories (no mocks of git itself).
"""

import subprocess

import pytest

from docsync.ingest.git_changes import GitError, get_changed_symbols, parse_diff_ranges


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def _commit(repo, files, msg):
    for name, text in files.items():
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if text is None:
            path.unlink()
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", msg)
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "t")
    _git(tmp_path, "config", "user.email", "t@t")
    return tmp_path


def test_parse_diff_ranges_new_old_and_status():
    diff = (
        "--- a/src/client.py\n+++ b/src/client.py\n@@ -5,2 +5,4 @@\n+x\n"
        "--- a/docs/readme.md\n+++ b/docs/readme.md\n@@ -1 +1 @@\n"
        "--- a/gone.py\n+++ /dev/null\n@@ -1,3 +0,0 @@\n"
        "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1,2 @@\n"
    )
    ranges = parse_diff_ranges(diff)
    assert ranges["src/client.py"]["new"] == [(5, 8)]
    assert ranges["src/client.py"]["old"] == [(5, 6)]
    assert "docs/readme.md" not in ranges
    assert ranges["gone.py"]["status"] == "deleted"
    assert ranges["new.py"]["status"] == "added"


def test_modified_added_deleted_and_cosmetic(repo):
    base = _commit(repo, {"a.py": "def keep(x=1):\n    return x\n\n\ndef drop():\n    return 0\n"}, "c0")
    head = _commit(repo, {"a.py": "def keep(x=2):\n    return x\n\n\ndef new_fn():\n    return 1\n"}, "c1")
    changed = {c.symbol.name: c for c in get_changed_symbols(str(repo), base, head)}
    assert changed["keep"].change_type == "modified" and changed["keep"].contract_changed
    assert changed["keep"].old_symbol.params[0].default == "1"
    assert changed["new_fn"].change_type == "added"
    assert changed["drop"].change_type == "deleted"


def test_comment_only_edit_is_marked_cosmetic(repo):
    base = _commit(repo, {"a.py": "def f(x):\n    return x\n"}, "c0")
    head = _commit(repo, {"a.py": "def f(x):\n    # explain\n    return x  # same\n"}, "c1")
    (cs,) = get_changed_symbols(str(repo), base, head)
    assert cs.contract_changed is False


def test_ignore_paths_skip_tests(repo):
    base = _commit(repo, {"tests/test_a.py": "def test():\n    pass\n"}, "c0")
    head = _commit(repo, {"tests/test_a.py": "def test():\n    return 1\n"}, "c1")
    assert get_changed_symbols(str(repo), base, head, ignore_paths=["tests/"]) == []


def test_bad_sha_raises_instead_of_returning_nothing(repo):
    _commit(repo, {"a.py": "x = 1\n"}, "c0")
    with pytest.raises(GitError):
        get_changed_symbols(str(repo), "deadbeef", "HEAD")
