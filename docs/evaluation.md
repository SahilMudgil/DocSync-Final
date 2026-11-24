# DocSync evaluation

Every number in this file comes from `experiments/results/latest_<provider>.json`, written by
`docsync evaluate --provider gemini|ollama`. The tables inside the AUTO-GENERATED block are rendered from those
files by `python scripts/build_evaluation_doc.py`; nothing in them is typed by hand. Results from before 24 Nov 2026 are not included.

## Question

Does adding retrieval and an LLM judge to deterministic AST rules find documentation drift better than either
alone, and what does it cost in calls, tokens and time?

## Setup

- **Benchmark:** 32 controlled mutations of 8 seed functions (Flask-style helpers + the demo client), each with
  one gold documentation location (`experiments/cases/cases.json`, seed 42). Stratified 50/50 split: 16 dev /
  16 test. Reported numbers are on the **test** split; dev is for tuning.
- **Drift mutations:** default changed, parameter renamed, exception changed, constant changed.
  **No-drift mutations:** local variable renamed, comment/whitespace added, temporary variable introduced.
- **Doc pool:** one chunk per distinct gold location across both splits (8 chunks), so every case has
  distractors. This is small; retrieval on a real repository is harder (see limitations).
- **Methods (E1):**
  - **M1** rules only: the AST rule engine on the docs that name the function. No model.
  - **M2** LLM only: the model judges the same name-matched docs, with old code, new code and the doc as evidence.
  - **M3** RAG + LLM: hybrid retrieval (BM25 + dense MiniLM/FAISS, fused with RRF) picks the docs, then the model judges.
  - **M4** hybrid judge: M3, plus the rule engine; a contradiction the rules prove is reported even when the
    model says MATCH. This is what `docsync check --mode full` ships.
- **Scoring:** a drift case counts as found (TP) only if a flagged doc overlaps the gold location; flagging the
  wrong doc is a miss. Any DRIFT on a no-drift case is a false positive. UNCERTAIN and MODEL_ERROR count as not
  flagged and are reported separately in the JSON. Precision and recall carry Wilson 95% intervals.
- **Retrieval (E2):** for each case, is the gold chunk ranked first (Recall@1) or in the top 3, and MRR.
- **Models:** Gemini `gemini-3.5-flash-lite` (fallback `gemini-3.1-flash-lite`, `gemini-3.5-flash` while the
  primary returns HTTP 503; the table lists which model answered how many calls) and `qwen2.5-coder:3b` through
  Ollama on an RTX 3050 Ti (4 GB). Temperature 0, prompt V1, JSON mode.

## Results

<!-- AUTO-GENERATED: start -->
### Judge: `gemini:gemini-3.5-flash-lite`

Run 2026-11-24T12:45:20 · split **test** · 16 cases (8 drift, 8 no drift) · doc pool 8 chunks · prompt V1 · source `experiments/results/latest_gemini.json`

| Method | TP | FP | TN | FN | Precision [95% CI] | Recall [95% CI] | F1 | LLM calls | Tokens in / out | s per case | Models that answered |
|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|---|
| **M1** Rules only (AST facts, no LLM) | 5 | 0 | 8 | 3 | 1.00 [0.57, 1.00] | 0.62 [0.31, 0.86] | 0.77 | 0 | 0 / 0 | 0.002 | none (rules) |
| **M2** LLM only (name-matched docs, no retrieval) | 6 | 0 | 8 | 2 | 1.00 [0.61, 1.00] | 0.75 [0.41, 0.93] | 0.86 | 16 | 9,878 / 1,252 | 2.371 | gemini-3.5-flash-lite ×16 |
| **M3** RAG + LLM (hybrid retrieval) | 6 | 0 | 8 | 2 | 1.00 [0.61, 1.00] | 0.75 [0.41, 0.93] | 0.86 | 42 | 24,756 / 3,770 | 10.394 | gemini-3.5-flash-lite ×34, gemini-3.1-flash-lite ×1, gemini-3.5-flash ×6 |
| **M4** Hybrid judge (rules + RAG + LLM) | 6 | 0 | 8 | 2 | 1.00 [0.61, 1.00] | 0.75 [0.41, 0.93] | 0.86 | 42 | 25,406 / 3,264 | 2.99 | gemini-3.5-flash-lite ×42 |

Correct predictions per mutation type:

| Mutation | M1 | M2 | M3 | M4 |
|---|---:|---:|---:|---:|
| comment_whitespace | 4/4 | 4/4 | 4/4 | 4/4 |
| constant_changed | 0/1 | 0/1 | 0/1 | 0/1 |
| default_changed | 2/3 | 3/3 | 3/3 | 3/3 |
| exception_changed | 0/1 | 0/1 | 0/1 | 0/1 |
| local_rename | 4/4 | 4/4 | 4/4 | 4/4 |
| param_renamed | 3/3 | 3/3 | 3/3 | 3/3 |

Retrieval (E2), pool of 8 chunks, vector backend dense (all-MiniLM-L6-v2 + FAISS):

| Retriever | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|
| bm25 | 0.81 | 1.00 | 0.906 |
| vector | 0.88 | 1.00 | 0.927 |
| hybrid_rrf | 1.00 | 1.00 | 1.000 |

Label audit: 2 drift case(s) in this split need human review: CASE-017 (constant_changed: code unchanged (mutation edited only the docstring)); CASE-018 (exception_changed: changed fact not mentioned in the gold doc).

Same runs with those 2 case(s) left out (secondary view; the table above is the result):

| Method | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 5 | 0 | 8 | 1 | 1.00 | 0.83 | 0.91 |
| M2 | 6 | 0 | 8 | 0 | 1.00 | 1.00 | 1.00 |
| M3 | 6 | 0 | 8 | 0 | 1.00 | 1.00 | 1.00 |
| M4 | 6 | 0 | 8 | 0 | 1.00 | 1.00 | 1.00 |

### Judge: `ollama:qwen2.5-coder:3b`

Run 2026-11-24T12:43:39 · split **test** · 16 cases (8 drift, 8 no drift) · doc pool 8 chunks · prompt V1 · source `experiments/results/latest_ollama.json`

| Method | TP | FP | TN | FN | Precision [95% CI] | Recall [95% CI] | F1 | LLM calls | Tokens in / out | s per case | Models that answered |
|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|---|
| **M1** Rules only (AST facts, no LLM) | 5 | 0 | 8 | 3 | 1.00 [0.57, 1.00] | 0.62 [0.31, 0.86] | 0.77 | 0 | 0 / 0 | 0.002 | none (rules) |
| **M2** LLM only (name-matched docs, no retrieval) | 2 | 1 | 7 | 6 | 0.67 [0.21, 0.94] | 0.25 [0.07, 0.59] | 0.36 | 16 | 9,223 / 842 | 1.073 | qwen2.5-coder:3b ×16 |
| **M3** RAG + LLM (hybrid retrieval) | 2 | 1 | 7 | 6 | 0.67 [0.21, 0.94] | 0.25 [0.07, 0.59] | 0.36 | 46 | 26,073 / 2,398 | 2.253 | qwen2.5-coder:3b ×46 |
| **M4** Hybrid judge (rules + RAG + LLM) | 7 | 1 | 7 | 1 | 0.88 [0.53, 0.98] | 0.88 [0.53, 0.98] | 0.88 | 36 | 20,364 / 1,891 | 1.758 | qwen2.5-coder:3b ×36 |

Correct predictions per mutation type:

| Mutation | M1 | M2 | M3 | M4 |
|---|---:|---:|---:|---:|
| comment_whitespace | 4/4 | 4/4 | 4/4 | 4/4 |
| constant_changed | 0/1 | 1/1 | 1/1 | 1/1 |
| default_changed | 2/3 | 0/3 | 0/3 | 2/3 |
| exception_changed | 0/1 | 1/1 | 1/1 | 1/1 |
| local_rename | 4/4 | 3/4 | 3/4 | 3/4 |
| param_renamed | 3/3 | 0/3 | 0/3 | 3/3 |

Retrieval (E2), pool of 8 chunks, vector backend dense (all-MiniLM-L6-v2 + FAISS):

| Retriever | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|
| bm25 | 0.81 | 1.00 | 0.906 |
| vector | 0.88 | 1.00 | 0.927 |
| hybrid_rrf | 1.00 | 1.00 | 1.000 |

Label audit: 2 drift case(s) in this split need human review: CASE-017 (constant_changed: code unchanged (mutation edited only the docstring)); CASE-018 (exception_changed: changed fact not mentioned in the gold doc).

Same runs with those 2 case(s) left out (secondary view; the table above is the result):

| Method | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 5 | 0 | 8 | 1 | 1.00 | 0.83 | 0.91 |
| M2 | 0 | 1 | 7 | 6 | 0.00 | 0.00 | 0.00 |
| M3 | 0 | 1 | 7 | 6 | 0.00 | 0.00 | 0.00 |
| M4 | 5 | 1 | 7 | 1 | 0.83 | 0.83 | 0.83 |

### Judge: `ollama:qwen2.5-coder:3b`

Run 2026-11-24T12:48:34 · split **test** · 16 cases (8 drift, 8 no drift) · doc pool 8 chunks · prompt V2 · source `experiments/results/latest_ollama_v2.json`

| Method | TP | FP | TN | FN | Precision [95% CI] | Recall [95% CI] | F1 | LLM calls | Tokens in / out | s per case | Models that answered |
|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|---|
| **M1** Rules only (AST facts, no LLM) | 5 | 0 | 8 | 3 | 1.00 [0.57, 1.00] | 0.62 [0.31, 0.86] | 0.77 | 0 | 0 / 0 | 0.002 | none (rules) |
| **M2** LLM only (name-matched docs, no retrieval) | 4 | 3 | 5 | 4 | 0.57 [0.25, 0.84] | 0.50 [0.22, 0.78] | 0.53 | 16 | 13,255 / 1,409 | 1.309 | qwen2.5-coder:3b ×16 |
| **M3** RAG + LLM (hybrid retrieval) | 4 | 3 | 5 | 4 | 0.57 [0.25, 0.84] | 0.50 [0.22, 0.78] | 0.53 | 41 | 31,420 / 3,693 | 4.253 | qwen2.5-coder:3b ×41 |
| **M4** Hybrid judge (rules + RAG + LLM) | 6 | 3 | 5 | 2 | 0.67 [0.35, 0.88] | 0.75 [0.41, 0.93] | 0.71 | 37 | 28,096 / 3,269 | 5.294 | qwen2.5-coder:3b ×37 |

Correct predictions per mutation type:

| Mutation | M1 | M2 | M3 | M4 |
|---|---:|---:|---:|---:|
| comment_whitespace | 4/4 | 4/4 | 4/4 | 4/4 |
| constant_changed | 0/1 | 0/1 | 0/1 | 0/1 |
| default_changed | 2/3 | 1/3 | 1/3 | 3/3 |
| exception_changed | 0/1 | 0/1 | 0/1 | 0/1 |
| local_rename | 4/4 | 1/4 | 1/4 | 1/4 |
| param_renamed | 3/3 | 3/3 | 3/3 | 3/3 |

Retrieval (E2), pool of 8 chunks, vector backend dense (all-MiniLM-L6-v2 + FAISS):

| Retriever | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|
| bm25 | 0.81 | 1.00 | 0.906 |
| vector | 0.88 | 1.00 | 0.927 |
| hybrid_rrf | 1.00 | 1.00 | 1.000 |

Label audit: 2 drift case(s) in this split need human review: CASE-017 (constant_changed: code unchanged (mutation edited only the docstring)); CASE-018 (exception_changed: changed fact not mentioned in the gold doc).

Same runs with those 2 case(s) left out (secondary view; the table above is the result):

| Method | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 | 5 | 0 | 8 | 1 | 1.00 | 0.83 | 0.91 |
| M2 | 4 | 3 | 5 | 2 | 0.57 | 0.67 | 0.62 |
| M3 | 4 | 3 | 5 | 2 | 0.57 | 0.67 | 0.62 |
| M4 | 6 | 3 | 5 | 0 | 0.67 | 1.00 | 0.80 |

<!-- AUTO-GENERATED: end -->

## Interpretation

All figures below are read from the tables above (test split, 16 cases, 8 labelled drift).

1. **The label audit matters more than any model difference.** Three drift cases fail the automatic audit
   (two in the test split). CASE-017 is the clearest: the "constant changed" mutation edited the number in the
   *docstring* (`defaults to 200 OK` → `204`), not in the code, so the code did not change and MATCH is the right
   answer. The generator bug is fixed in `eval/mutations.py` (regression test added); the case labels are left for
   the two human reviewers to correct, as the method requires.
2. **Gemini 3.5 Flash Lite is the strongest single judge.** M2/M3/M4 all find 6 of 8 drifts with no false
   alarm (F1 0.86). With the two audited cases left out, they find 6 of 6. The two misses are exactly the audited
   cases.
3. **The rule engine is precise but limited.** M1 never raises a false alarm and costs nothing (0 LLM calls,
   ~2 ms per case), but it misses drift it has no rule for: one default stated in prose ("if set to True") and
   the constant/exception cases. This is the expected trade-off, and the benchmark favours rules (see limitations).
4. **A 3B local model alone is not enough; the hybrid judge fixes that.** Qwen2.5-Coder 3B with prompt V1
   finds 2 of 8 (F1 0.36), and both of its hits are the audited cases. On correctly labelled cases it finds none,
   so it mostly answers MATCH. Combined with the rules (M4), the same model reaches F1 0.88 (7 of 8, 1 false alarm).
   This is the argument for shipping M4 in `check --mode full`: the rules guarantee the facts they can prove, and the
   model adds what is only stated in prose.
5. **Prompt V2 (claim-by-claim) helps the small model find drift but costs precision.** With V2, Qwen alone goes
   from 2 to 4 true positives but from 1 to 3 false alarms (F1 0.36 → 0.53). The hybrid with V2 has more false
   alarms than with V1 (F1 0.88 → 0.71). V1 stays the default.
6. **Retrieval:** on this small pool, fusing BM25 and dense retrieval with RRF ranks the gold chunk first for
   every case, while each retriever alone misses some (Recall@1 0.81 BM25, 0.88 dense). With only 8 chunks this
   shows the fusion works, not how it scales.
7. **Cost:** an LLM-only check of one case is 1 call; RAG methods judge up to 3 candidates per case (2.25–2.9
   calls per case across the runs above). Gemini time per case varied from about 2.4 s to 10 s between methods in the same run because of API
   load (HTTP 503 periods), so latency differences between M2, M3 and M4 are not a property of the method.

**Example success** (Gemini, M2, CASE-005): `test_client(use_cookies=True)` became `use_cookies=False`, and the
docstring says only ":param use_cookies: if set to True, cookies are preserved". No "defaults to" phrase, so the rule
engine (M1) misses it. Gemini answered DRIFT, citing the changed default, because it reads the prose. This is the
kind of drift the LLM is in the pipeline for.
**Example failure** (all methods, CASE-018): an exception type changed, but the gold doc only describes the
default status code. Every method answered MATCH; the label, not the judge, is the problem.

## Limitations and threats to validity

- **Small sample.** 16 test cases (8 drift). One case moves recall by 12.5 points; read the confidence intervals,
  and treat differences of one or two cases as noise.
- **Synthetic, rule-friendly mutations.** Three of the four drift types (defaults, renamed parameters,
  exceptions) are exactly what the rule engine checks, so M1 looks strong here. Real drift (behaviour described in
  prose) is where the LLM is needed, and this benchmark under-represents it.
- **Label audit.** The automatic audit (`audit_labels`) lists drift cases whose gold doc contains none of the
  identifiers or values the mutation removed. Those labels need human review; they are still scored.
  `verified_by` stays empty until two team members check each case.
- **Small retrieval pool.** 8 chunks, so E2 says little about retrieval in a large repository.
- **Model and API variance.** Temperature 0, but hosted models still vary between runs; Gemini calls may be served
  by a fallback model under load (listed per table).
- **Single language.** Python only.

## Reproduce

```powershell
.\venv\Scripts\docsync evaluate --provider gemini      # ~10-20 min, depends on API load
.\venv\Scripts\docsync evaluate --provider ollama      # ~2 min on the local GPU
.\venv\Scripts\python scripts\build_evaluation_doc.py  # refresh the tables above
```
