# DocSync

**Find documentation that a code change made wrong, explain why with cited evidence, and propose a fix that
applies with `git apply`.** Runs on every pull request, in a pre-push hook, from the CLI, or in a dashboard.

> Course project for CSE 4011 *Intelligent Developer Tools and AI DevOps Workflows* (BML Munjal University,
> 2026-27).

```
PR / commit range
  │  git diff -U0 (base..head)                       ingest/git_changes.py
  ▼
Changed symbols  ── Python AST: params, defaults, raises; AST fingerprint skips comment/format-only edits
  │
  ▼
Candidate docs   ── Markdown/RST sections + docstrings, ranked by Reciprocal Rank Fusion (k=60) of
  │                  BM25 · MiniLM+FAISS (full mode) or TF-IDF (fast mode) · code search (local or Sourcegraph)
  ▼
Evidence         ── E1 old code · E2 new code · E3-E5 callers · D1 doc   (fenced as data, not instructions)
  │
  ▼
Judge            ── fast: AST rule engine (defaults, renamed params, exceptions, deleted symbols)
  │                 full: Gemini / Ollama with guardrails + the rule engine (proven drift is never overruled)
  ▼
Repair           ── corrected text → whole-file unified diff (difflib) → `git apply --check`
  │
  ▼
Report           ── Markdown + JSON · PR comment · inline annotations · Sweep issue · dashboard
```

## Quick start (Windows, PowerShell)

```powershell
uv venv venv --python 3.12
$env:VIRTUAL_ENV = "venv"; uv pip install -r requirements.txt -e .
uv pip install torch --index-url https://download.pytorch.org/whl/cpu; uv pip install -r requirements-ml.txt   # full mode
copy .env.example .env    # add GEMINI_API_KEY (more keys: GEMINI_API_KEY_2 ... _9)
.\venv\Scripts\docsync doctor
```

`doctor` shows what can run: git, how many Gemini keys, whether Ollama is up with the configured model pulled,
and whether dense embeddings are installed.

## The 1-minute demo

```powershell
.\venv\Scripts\docsync demo                                # fast mode, ~3 s, no network
.\venv\Scripts\docsync demo --mode full --provider gemini  # LLM judge, ~1 min
.\start.ps1                                               # local Ollama + dashboard on http://localhost:8501
```

`demo` builds a real git repository in `demo_output/demo_repo` with three commits and checks them:

| Commits | Change | What DocSync reports |
|---|---|---|
| C0 → C1 | internal refactor, comment added | no drift |
| C1 → C2 | `timeout` 30 → 60, `retries` renamed `max_retries`, docs untouched | DRIFT in `docs/usage.md` and in the docstring, example `fetch_data(..., retries=5)` flagged, fix patch |
| C2 → C3 | DocSync's patch applied with `git apply` and committed | docs match the code again |

Artifacts written: `step1_refactor.json/.md`, `step2_breaking.json/.md`, `docsync_fix.patch`, `latest.json`.

## Commands

| Command | What it does |
|---|---|
| `docsync check --base main [--head HEAD] [--mode fast\|full] [--strict]` | check the docs affected by a commit range |
| `docsync scan [--mode full] [--limit N]` | audit every documented function; prints a 0–100 documentation health score |
| `docsync ask "How is the timeout configured?"` | RAG answer with file:line citations |
| `docsync apply-patch --input results/latest.json [--apply]` | write (and apply) the proposed fixes as one git patch |
| `docsync comment / annotate / open-issue --input results/latest.json` | PR comment, inline annotations, Sweep issue (CI) |
| `docsync install-hook` | git pre-push hook that warns about drift (never blocks) |
| `docsync evaluate --provider gemini\|ollama` | benchmark: methods M1–M4 and retrieval comparison |
| `docsync prompt-lab --provider gemini` | prompt-engineering lab (docstring V1 vs V2, refactor, explain) |

Exit codes: `0` ok · `1` drift found with `--strict` · `2` error (bad ref, model unavailable, missing file).

## Models: where each one is used

All model names live in [`config/default.yaml`](config/default.yaml); `.env` can override them.

| Role | Model | Runs on |
|---|---|---|
| Judge, repair, Q&A (`--mode full`) | **Gemini `gemini-3.5-flash-lite`**; on HTTP 503 it falls back to `gemini-3.1-flash-lite`, then `gemini-3.5-flash` | Google API, keys rotated (`GEMINI_API_KEY`, `_2` … `_9`) |
| Open-weights judge (comparison, private code) | **`qwen2.5-coder:3b`** via Ollama | local GPU (the repo uses a portable Ollama in `../ollama`) |
| Fast mode / CI default | AST rule engine (no model) | anywhere |
| Embeddings (full mode) | `all-MiniLM-L6-v2` + FAISS | local CPU |
| Offline tests only | scripted test model (`provider: fake`) | pytest; its output is never reported as a result |

Every report prints the models that actually answered, including fallbacks, and the real token counts
returned by the provider.

## Evaluation

`docsync evaluate` runs the benchmark in `experiments/cases/cases.json` (32 controlled mutations of Flask-style
functions; 16 dev / 16 test, seed 42) and writes JSON plus a Markdown report generated from that JSON.
Results and how to read them: [`docs/evaluation.md`](docs/evaluation.md). Every number there comes from
`experiments/results/latest_<provider>.json`.

## CI/CD and deployment

- `.github/workflows/test.yml`: lint, 97 offline tests on Python 3.10 and 3.12, smoke evaluation, demo, Docker build.
- `.github/workflows/docsync-pr.yml`: DocSync on every PR (full mode when the `GEMINI_API_KEY` secret exists).
- `.github/workflows/build-image.yml` + [`deploy/DEPLOY.md`](deploy/DEPLOY.md): Azure Container Apps
  (prepared, not executed).
- `docker compose up` runs the dashboard; `--profile ollama` adds a GPU Ollama container.

## Repository layout

```
docsync/            ingest/ retrieval/ rag/ drift/ llm/ report/ eval/ + pipeline.py cli.py demo.py
dashboard/          Streamlit app
tests/              unit/ integration/ (offline; conftest forces TF-IDF and no keys)
config/             default.yaml (all tunables and model names)
experiments/        cases/ configs/ results/ reports/  
docs/               evaluation results and ethics notes
deploy/             Azure Container Apps scripts
demo/patches/       code_change_without_docs.patch (one-command demo PR)
```

## Limitations

Python only; rules cover defaults, parameter names, exceptions and deleted symbols, and anything else needs the
LLM. The benchmark is small and synthetic (see the label audit in the evaluation report). DocSync proposes fixes;
a human reviews and merges. More in [`docs/ethics_limitations.md`](docs/ethics_limitations.md).


## AI assistance

The first version was scaffolded with Google Antigravity. The 1.0 hardening pass was done with Claude Code;
every change is covered by tests.
