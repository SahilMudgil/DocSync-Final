# A3 Submission: Final Group & Self Contribution Matrix

**Course:** CSE 4011 — Intelligent Developer Tools and AI DevOps Workflows  
**Project:** DocSync (v1.0.0)

> Fill in your team's member names, roll numbers, and verified percentage splits prior to submission.

| Student Name | Roll Number | Modules & Deliverables Owned | Self-Assessment / Contribution (%) |
|---|---|---|---|
| *[Member 1]* | *[Roll No.]* | AST parser, git diff ingestion, deterministic rule engine, CLI & patch application | *[25%]* |
| *[Member 2]* | *[Roll No.]* | Hybrid RAG retrieval (BM25 + FAISS/MiniLM + LangChain/ChromaDB), Sourcegraph client | *[25%]* |
| *[Member 3]* | *[Roll No.]* | Gemini/Ollama LLM clients, Prompt Lab (V1/V2), `gen-tests` module, E1/E2 evaluation | *[25%]* |
| *[Member 4]* | *[Roll No.]* | Streamlit 7-page dashboard, GitHub Actions CI/CD, Sweep issue flow, Docker/Azure, A1–A3 docs & PPT | *[25%]* |

## Verification Checklist Before Viva
- [ ] Run `.\venv\Scripts\docsync doctor` and confirm `git`, `gemini`, and `dense embeddings` show `[ok]`
- [ ] Run `.\venv\Scripts\pytest -q` (`101 passed`)
- [ ] Run `.\venv\Scripts\docsync demo` (fast mode) and `.\start.ps1 -NoOllama` (dashboard on `:8501`)
- [ ] Review `docs/evaluation.md` and `docs/ethics_limitations.md` for Q&A defense
