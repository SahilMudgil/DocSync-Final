# A3 Submission: Final Project Report — DocSync

**Course:** CSE 4011 — Intelligent Developer Tools and AI DevOps Workflows  
**Institution:** BML Munjal University (Academic Year 2026–27, 7th Semester)  
**Version:** DocSync 1.0.0  

---

## 1. Executive Summary & Problem Statement
Software repositories continuously change their function signatures, default parameter values, and exception behavior across pull requests, while Markdown documentation, RST files, and docstrings silently become stale. Traditional linters verify syntax and formatting, not semantic consistency between code and prose.

**DocSync** is an evidence-grounded documentation drift detection and repair platform for Python repositories. It integrates deterministic AST static analysis, hybrid Retrieval-Augmented Generation (BM25 + dense MiniLM/FAISS and LangChain + ChromaDB), guarded LLM judging (Gemini and local Ollama), documentation-based `pytest` generation (`docsync gen-tests`), and automated CI/CD workflows (GitHub Actions, PR annotations/comments, Sweep.dev issue creation, and a 7-page Streamlit dashboard).

---

## 2. System Architecture

```text
PR / Commit Range (git diff -U0 base..head)        [docsync/ingest/git_changes.py]
   │
   ▼
Python AST Symbol & Contract Fingerprint           [docsync/ingest/code_parser.py]
   │  (skips comment/formatting-only edits)
   ▼
Hybrid RAG Candidate Retrieval (RRF k=60)          [docsync/retrieval/]
   │  BM25 + MiniLM/FAISS (or ChromaDB) + Local/Sourcegraph caller search
   ▼
Fenced Evidence Pack (E1 old, E2 new, E3+ callers, D1 doc)  [docsync/rag/evidence.py]
   │
   ▼
Judge:
  ├── Fast mode: Deterministic AST Rule Engine     [docsync/drift/rule_based.py]
  └── Full mode: Hybrid Judge (Rules + LLM)        [docsync/drift/judge.py]
   │             (LLM cannot overrule AST-proven drift)
   ▼
Repair & Safe Patch (difflib + git apply --check)  [docsync/drift/repair.py, report/patch.py]
   │
   ▼
Reports & Automation: CLI · Streamlit Dashboard · GitHub PR Comments/Annotations · Sweep Issues
```

### Core Modules Implemented
* **Ingestion (`docsync/ingest/`):** Git diff parsing, Python `ast` symbol/parameter/default/exception extraction, Markdown/RST section chunking, and AST example validation (`docsync/drift/example_check.py`, never executes doc code).
* **Retrieval & RAG (`docsync/retrieval/`, `docsync/rag/`):**
  * Custom Hybrid RRF (`BM25Retriever` + `DenseVectorStore` with `all-MiniLM-L6-v2` + FAISS, or `TfidfVectorStore` offline fallback).
  * **LangChain + ChromaDB Engine (`docsync/rag/langchain_bot.py`):** `ChromaVectorStore` + `BaseRetriever` + LCEL chain (`RunnableLambda`, `ChatPromptTemplate`) selectable via `--rag-engine langchain` and in the Streamlit **Ask** page.
  * **Code Search (`docsync/retrieval/code_search.py`):** `LocalSearchProvider` and `SourcegraphProvider` (GraphQL API with automatic local fallback; optional Docker profile in `docker-compose.yml`).
* **LLM Layer (`docsync/llm/`):**
  * **Gemini (`gemini.py`):** `gemini-3.5-flash-lite` with HTTP 503 fallback (`gemini-3.1-flash-lite`, `gemini-3.5-flash`), key rotation (`GEMINI_API_KEY`…`_9`), hedged retries, and secret redaction (`redact()`).
  * **Ollama (`ollama.py`):** Local open-weights inference (e.g., `qwen2.5-coder:3b`, `codellama:latest`) with constrained JSON decoding.
* **AI Test Generator (`docsync/testgen.py`):** Generates `pytest` suites from AST contracts, docstrings, and external docs, checks syntax via `ast.parse()`, and optionally executes `pytest --cov`.
* **DevOps & CI/CD (`.github/workflows/`, `deploy/`, `sweep.yaml`):**
  * `test.yml` (offline lint, pytest, smoke evaluation, demo, Docker build)
  * `docsync-pr.yml` (PR drift checks, inline annotations, PR comments, Sweep issues with bot/branch/label loop guards)
  * `Dockerfile`, `docker-compose.yml` (dashboard, optional GPU Ollama, optional Sourcegraph OSS), and prepared Azure Container Apps deployment (`deploy/DEPLOY.md`).

---

## 3. Experimental Evaluation & Prompt Engineering

### 3.1 Drift Detection Ablation (`docs/evaluation.md` — 16 Test Cases, Seed 42)
* **Benchmark:** 32 controlled mutations of 8 seed functions (16 dev / 16 test; defaults, parameter renames, exceptions, constants, plus no-drift refactors).
* **Results with `gemini:gemini-3.5-flash-lite` (Test Split):**
  * **M1 (Rules only):** Precision `1.00`, Recall `0.62`, F1 `0.77`, `0` LLM calls (`0.002 s/case`).
  * **M2 (LLM only):** Precision `1.00`, Recall `0.75`, F1 `0.86`, `16` LLM calls (`2.371 s/case`).
  * **M3 (RAG + LLM):** Precision `1.00`, Recall `0.75`, F1 `0.86`, `42` LLM calls (`10.394 s/case`).
  * **M4 (Hybrid Judge — Rules + RAG + LLM):** Precision `1.00`, Recall `0.75`, F1 `0.86`, `42` LLM calls (`2.99 s/case`).
* **Results with Local Open-Weights `ollama:qwen2.5-coder:3b` (Test Split):**
  * M2/M3 LLM alone dropped to Recall `0.25` (F1 `0.36`), whereas **M4 (Hybrid Judge)** recovered to Precision `0.88`, Recall `0.88`, **F1 `0.88`** because deterministic AST rules prevent the small local model from overlooking parameter/default contradictions.
* **Retrieval Evaluation (E2, Dense `all-MiniLM-L6-v2` + FAISS):**
  * BM25 alone: Recall@1 `0.81`, MRR `0.906`
  * Dense Vector alone: Recall@1 `0.88`, MRR `0.927`
  * **Hybrid RRF:** Recall@1 **`1.00`**, Recall@3 **`1.00`**, MRR **`1.000`**

### 3.2 Prompt Engineering Lab (`docsync/eval/prompt_lab.py`)
* Compares V1 vs V2 across **Docstring Completion**, **Code Refactoring** (`REFACTOR_V1` vs `REFACTOR_V2` with guard-clause & type-annotation rules), **3-Line Code Explanation** (`EXPLAIN_V1` vs `EXPLAIN_V2` with few-shot strict 3-line formatting), and **Drift Judge** (unstructured V1 vs claim-by-claim JSON V2).
* On `qwen2.5-coder:3b` (`experiments/reports/latest_prompt_lab.md` prior run), structured Google-style Docstring V2 improved completeness from `0.97` to `1.00` (`+2.6%`), while `REFACTOR_V1` achieved `100.0%` `ast.parse` compilation rate.
* On local `ollama:llama3.2:1b` (`experiments/reports/latest_prompt_lab.md` latest run with V1 vs V2 across all tasks):
  * **Docstring Completion:** `1.00` (V1) -> `1.00` (V2)
  * **Code Refactoring (`ast.parse` validity):** `0.0%` (V1) -> **`100.0%` (V2)** (`+100.0 pp`)
  * **Code Explanation (3-Line Format Adherence):** `0.0%` (V1) -> **`87.5%` (V2)** (`+87.5 pp`)

### 3.3 Live Verification on This Environment
* **Automated Test Suite:** `ruff check` passed with zero issues; `pytest -q` passed **`101 passed`** (offline unit + integration tests covering AST parsing, rule engine, retrieval, judge, GitHub loop guards, LangChain + ChromaDB, and `gen-tests`).
* **AI Test Generation (`docsync gen-tests`):** On `examples/demo_project/client.py` with Gemini `gemini-3.5-flash-lite`, generated 6 `pytest` unit tests (`syntax_ok=True`) that passed `6/6` in `0.14 s` with **`100%` statement coverage**.
* **LangChain + ChromaDB Q&A (`docsync ask --rag-engine langchain`):** Verified end-to-end with dense MiniLM embeddings + ChromaDB + BM25 RRF + Gemini `gemini-3.5-flash-lite`, returning cited repository answers.

---

## 4. Ethics, Responsible AI & Limitations (`docs/ethics_limitations.md`)
1. **Human-in-the-Loop Guarantee:** DocSync never auto-merges or executes untrusted doc examples (`ast`-only inspection; patches validated via `git apply --check`).
2. **Prompt Injection Defense:** Repository code and doc snippets are fenced inside `<<< ... >>>` markers; system prompts instruct the judge to treat fenced text strictly as data.
3. **Privacy Option:** Sensitive codebases can switch `--provider ollama` for 100% local inference or `--mode fast` for zero-LLM deterministic checks.
4. **Known Limitations:** Python-only (`ast`), synthetic 32-case benchmark (`review.csv` pending second-reviewer sign-off), and live Sweep.dev / Sourcegraph end-to-end integration prepared but awaiting live remote credentials.
