# A2 Submission: Mid-Term Progress Report

**Course:** CSE 4011 — Intelligent Developer Tools and AI DevOps Workflows  
**Project:** DocSync (v1.0.0)

---

## 1. Progress vs. Plan
All planned A2 engineering components are implemented and verified offline (`101 passed` in `pytest`, `ruff check` passing) and online with Gemini (`gemini-3.5-flash-lite`) and dense embeddings (`all-MiniLM-L6-v2`):

| Planned Component | Implemented Artifact | Verification Status |
|---|---|---|
| **RAG Q&A Bot (Custom + LangChain/ChromaDB)** | `docsync/rag/qa_bot.py`, `docsync/rag/langchain_bot.py` | Verified via `pytest` and live `docsync ask --rag-engine langchain` (`gemini-3.5-flash-lite`, 41.93 s, cited sources) |
| **GitHub Actions CI/CD + Sweep.dev Flow** | `.github/workflows/docsync-pr.yml`, `sweep.yaml`, `docsync/report/github_issue.py` | Unit-tested loop guards & duplicate prevention (`tests/unit/test_github_flow.py`) |
| **Documentation-Based Test Generation** | `docsync/testgen.py`, `docsync gen-tests`, `dashboard/views/testgen.py` | Verified on `examples/demo_project/client.py`: generated 6 passing tests, **100% statement coverage** |
| **Sourcegraph Semantic Search** | `docsync/retrieval/code_search.py`, `docker-compose.yml` (`sourcegraph` profile) | `SourcegraphProvider` unit-tested (`tests/unit/test_sourcegraph.py`) with automatic local fallback |
| **Interactive Web Prototype** | `dashboard/streamlit_app.py` (7 views including Demo, Check, Scan, Ask, Test Generator, Evaluation, System) | Running locally on `http://localhost:8501` |

---

## 2. Highlighted A2 Demos & Observed Evidence

### 2.1 LangChain + ChromaDB Repository Q&A (`docsync ask --rag-engine langchain`)
* Indexes repository documentation and Python docstrings into **ChromaDB** (`ChromaVectorStore`) alongside **BM25**, fused with Reciprocal Rank Fusion inside a LangChain `BaseRetriever` and LCEL chain (`RunnableLambda` + `ChatPromptTemplate`).
* Live query (`"How does the hybrid judge handle disagreements between rules and LLM?"`) returned a grounded answer citing `docs/ethics_limitations.md:24-39`, `docs/evaluation.md:7-11`, and `README.md:120-126`.

### 2.2 AI Test Generation (`docsync gen-tests`) vs. Manual/IDE Testing
* Command executed:
  `docsync gen-tests examples/demo_project/client.py --provider gemini --out results/generated_tests/test_client_gemini.py --run`
* Output: 6 `pytest` unit tests covering happy paths, parameter defaults (`timeout=40, retries=4`), and `ValueError` error paths (`pytest.raises`), passing in `0.14 s` with **100% statement coverage** (`8/8` statements).
* Compared with IDE tools like CodiumAI/Codeium, embedding test generation directly into DocSync's CLI ties tests to external Markdown documentation as well as function docstrings and enforces `ast.parse()` validation before execution.

---

## 3. Risks & Next Steps for A3
1. **Free-tier Gemini RPM limits:** Batch benchmarks (`prompt-lab`, `evaluate`) require either key rotation (`GEMINI_API_KEY_2..9`) or local Ollama execution (`qwen2.5-coder:3b` / `codellama:latest`).
2. **Live External Instances:** Live Sweep.dev GitHub App and live Sourcegraph OSS container integration require pushing to a configured GitHub repository / starting the `sourcegraph` Docker Compose profile.
3. **Benchmark Human Verification:** `experiments/cases/review.csv` flags `CASE-010`, `CASE-017`, and `CASE-018` for team sign-off.
