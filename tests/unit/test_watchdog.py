"""
Unit tests for Watchdog file-system monitoring and production service-health checks.
Runs completely offline using a temporary git repository and mocked HTTP probes.
"""

import subprocess
from unittest.mock import patch

from docsync.cli import main
from docsync.watch import analyze_changed_file, check_services_health, is_watched_path, read_recent_jsonl


def test_is_watched_path_filters_ignored_and_non_code():
    assert is_watched_path("docsync/cli.py") is True
    assert is_watched_path("docs/usage.md") is True
    assert is_watched_path("venv/lib/site.py") is False
    assert is_watched_path(".git/COMMIT_EDITMSG") is False
    assert is_watched_path(".docsync_cache/watchdog_events.jsonl") is False
    assert is_watched_path("image.png") is False


def test_analyze_changed_file_detects_drift_against_head(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)

    py_file = tmp_path / "client.py"
    doc_file = tmp_path / "README.md"
    py_file.write_text("def fetch(url, timeout=30):\n    return url, timeout\n", encoding="utf-8")
    doc_file.write_text("# Client\n`fetch(url, timeout=30)` has timeout defaulting to 30.\n", encoding="utf-8")

    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    # Modify default in working tree without updating README.md
    py_file.write_text("def fetch(url, timeout=60):\n    return url, timeout\n", encoding="utf-8")

    event = analyze_changed_file(str(tmp_path), str(py_file), mode="fast")
    assert event["status"] == "drift_detected"
    assert event["drift_count"] >= 1
    assert event["drifts"][0]["symbol"] == "fetch"

    logged = read_recent_jsonl(tmp_path / ".docsync_cache" / "watchdog_events.jsonl")
    assert len(logged) == 1
    assert logged[0]["file"] == "client.py"


def test_check_services_health_reports_status_and_latencies():
    with patch("docsync.watch._probe_http", return_value=(True, 12.4, "HTTP 200")):
        with patch("docsync.watch.provider_status", return_value={
            "gemini": {"available": True, "keys": 1, "model": "gemini-3.5-flash-lite"},
            "ollama": {"available": True, "url": "http://127.0.0.1:11434", "model": "qwen2.5-coder:3b"},
        }):
            health = check_services_health()
    assert health["overall_status"] == "healthy"
    names = {s["service"] for s in health["services"]}
    assert {"Gemini API", "Ollama Server", "Sourcegraph OSS", "Streamlit Dashboard", "Dense Embeddings"} == names


def test_cli_watch_once():
    with patch("docsync.watch._probe_http", return_value=(True, 5.0, "HTTP 200")):
        with patch("sys.argv", ["docsync", "watch", "--once"]):
            rc = main()
    assert rc == 0
