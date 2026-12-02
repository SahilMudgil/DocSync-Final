# A1 Submission: Project Charter, Timeline & Team Responsibility Matrix

**Course:** CSE 4011 — Intelligent Developer Tools and AI DevOps Workflows  
**Institution:** BML Munjal University (Academic Year 2026–27, 7th Semester)  
**Project Title:** DocSync — Evidence-Grounded Documentation Drift Detection & Repair in CI/CD

---

## 1. One-Page Project Charter / Synopsis

### Problem Statement
In fast-moving software repositories, source code evolves continuously through pull requests while READMEs, API docs, and docstrings fall behind. Existing linters check formatting or syntax, not whether documentation claims (parameter names, default values, raised exceptions, or behavioral contracts) still match the current code.

### Objectives & Outcomes
1. **Deterministic + Semantic Drift Detection:** Combine Python `ast` contract extraction (`docsync/ingest/code_parser.py`, `docsync/drift/rule_based.py`) with hybrid RAG retrieval (`BM25` + `MiniLM/FAISS` / `ChromaDB` + `LocalSearchProvider`/`SourcegraphProvider`) and LLM judging (`Gemini` / local `Ollama`).
2. **Evidence-Grounded Explanations & Safe Patches:** Cite exact numbered evidence (`E1` old code, `E2` new code, `E3+` callers, `D1` doc) and produce whole-file unified diffs checked with `git apply --check` (`docsync/report/patch.py`). DocSync proposes fixes; humans review and merge.
3. **Developer & CI/CD Integration:** Provide a CLI (`docsync`), Streamlit web dashboard (`dashboard/streamlit_app.py`), Git `pre-push` hook, GitHub Actions PR workflow (`.github/workflows/docsync-pr.yml`), and Sweep.dev issue creation (`docsync open-issue --label sweep`).
4. **Repository Q&A & Documentation-Based Test Generation:** Provide citation-grounded repository Q&A (`docsync ask` with both custom RRF and LangChain + ChromaDB engines) and `pytest` generation (`docsync gen-tests`).

### Methodology & Architecture
1. **Ingest:** `git diff -U0 base..head` maps changed lines to Python symbols and AST contract fingerprints.
2. **Retrieve:** Reciprocal Rank Fusion (`k=60`) fuses BM25, dense/TF-IDF vectors (FAISS or ChromaDB), and caller code search (local or Sourcegraph GraphQL).
3. **Judge & Repair:** Fast mode runs deterministic AST rules offline; Full mode runs the hybrid judge (rules cannot be overruled by the LLM) and generates minimal doc-only patches.
4. **Verify & Report:** Output JSON/Markdown reports, PR comments, GitHub Actions annotations, Sweep issues, and interactive dashboard views.

---

## 2. Project Timeline (Semester Schedule)

| Phase | Target Week | Milestone | Status |
|---|---|---|---|
| **Phase 1 (A1)** | Aug 24 – Sep 21 | Problem definition, AST parser, Prompt Lab (V1/V2), Sourcegraph provider, repo charter | Completed |
| **Phase 2 (A2)** | Sep 22 – Oct 9 | Hybrid RAG + Q&A bot (Custom RRF + LangChain/ChromaDB), `gen-tests`, GitHub Actions + Sweep workflow, Streamlit prototype | Completed |
| **Phase 3 (A3)** | Oct 10 – Nov 24 | End-to-end hardening, 32-case benchmark (`E1`/`E2`), ethics & limitations audit, Docker/Azure packaging, final report & slides | Completed |

---

## 3. Team Responsibility Matrix (Fill In Member Names & Roll Numbers)

| Role | Team Member (Name / Roll No.) | Primary Responsibilities | Key Owned Modules |
|---|---|---|---|
| **Lead / Pipeline & AST** | *[Member 1 — Name, Roll No.]* | Git diff ingestion, AST parser, deterministic rule engine, CLI & patch safety | `docsync/ingest/`, `docsync/drift/`, `docsync/cli.py` |
| **RAG, Embeddings & Code Search** | *[Member 2 — Name, Roll No.]* | BM25, FAISS/MiniLM, LangChain + ChromaDB Q&A bot, Sourcegraph GraphQL client | `docsync/retrieval/`, `docsync/rag/` |
| **LLM Prompts, Test Gen & Eval** | *[Member 3 — Name, Roll No.]* | Gemini/Ollama clients, Prompt Lab V1/V2, `gen-tests`, benchmark suite (`E1`/`E2`) | `docsync/llm/`, `docsync/eval/`, `docsync/testgen.py` |
| **Dashboard, CI/CD & Docs** | *[Member 4 — Name, Roll No.]* | Streamlit UI, GitHub Actions workflows, Sweep.dev issue flow, Docker/Azure deploy, reports | `dashboard/`, `.github/workflows/`, `deploy/`, `docs/` |
