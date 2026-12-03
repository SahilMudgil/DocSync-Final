"""
Tests for LangChain + ChromaDB RAG bot and documentation-based AI test generator.
Runs completely offline using FakeChatModel and TF-IDF embeddings.
"""

from unittest.mock import patch

import pytest

from docsync.cli import main
from docsync.models import DocChunk
from docsync.rag.qa_bot import create_qa_bot
from docsync.testgen import generate_tests_for_file


def test_chroma_vector_store_and_langchain_qa_bot():
    pytest.importorskip("chromadb")
    pytest.importorskip("langchain_core")
    from docsync.rag.langchain_bot import ChromaVectorStore, LangChainQABot

    chunks = [
        DocChunk(
            id="c1",
            file="docs/network.md",
            start_line=1,
            end_line=8,
            text="fetch_data defaults timeout to 30 seconds and retries 3 times.",
            mentioned_symbols=["fetch_data", "timeout"],
        ),
        DocChunk(
            id="c2",
            file="docs/auth.md",
            start_line=1,
            end_line=6,
            text="API authentication uses Bearer tokens in the Authorization header.",
            mentioned_symbols=["auth"],
        ),
    ]
    store = ChromaVectorStore(chunks, backend="tfidf")
    assert store.backend == "chroma-tfidf"
    hits = store.search("timeout retries fetch_data", top_k=2)
    assert hits and hits[0][0].file == "docs/network.md"

    bot = create_qa_bot(chunks, provider="fake", rag_engine="langchain")
    assert isinstance(bot, LangChainQABot)
    resp = bot.answer_query("What is the default timeout for fetch_data?")
    assert resp["rag_engine"] == "langchain"
    assert resp["context_chunks_count"] >= 1
    assert any(c["file"] == "docs/network.md" for c in resp["citations"])


def test_langchain_qa_bot_empty_corpus():
    pytest.importorskip("chromadb")
    pytest.importorskip("langchain_core")
    from docsync.rag.langchain_bot import LangChainQABot

    bot = LangChainQABot([], provider="fake")
    resp = bot.answer_query("Anything?")
    assert resp["citations"] == []
    assert resp["context_chunks_count"] == 0


def test_generate_tests_for_file_offline(tmp_path):
    out_file = tmp_path / "test_client_gen.py"
    res = generate_tests_for_file(
        "examples/demo_project/client.py",
        repo_path=".",
        provider="fake",
        out_file=str(out_file),
        run_pytest=True,
    )
    assert res["syntax_ok"] is True
    assert res["symbols_count"] >= 1
    assert out_file.is_file()
    assert res["pytest_exit_code"] == 0


def test_cli_gen_tests_command(tmp_path):
    out_file = tmp_path / "test_cli_gen.py"
    with patch(
        "sys.argv",
        [
            "docsync",
            "gen-tests",
            "examples/demo_project/client.py",
            "--provider",
            "fake",
            "--out",
            str(out_file),
        ],
    ):
        rc = main()
    assert rc == 0
    assert out_file.is_file()
