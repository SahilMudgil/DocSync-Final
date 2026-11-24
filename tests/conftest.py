"""Test settings: every test runs offline, without API keys, Ollama or the neural embedding model."""

import pytest


@pytest.fixture(autouse=True)
def offline_env(monkeypatch):
    monkeypatch.setenv("DOCSYNC_EMBEDDING_BACKEND", "tfidf")
    for name in ("DOCSYNC_PROVIDER", "DOCSYNC_LLM_PROVIDER", "GITHUB_TOKEN", "GITHUB_REPOSITORY", "PR_NUMBER",
                 "SOURCEGRAPH_URL", "SOURCEGRAPH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
