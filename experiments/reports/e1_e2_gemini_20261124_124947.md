# DocSync evaluation — E1_E2

**Date:** 2026-11-24T12:45:20 · **Judge model:** `gemini:gemini-3.5-flash-lite` · **Prompt:** V1 · **Split:** test (16 cases: 8 drift, 8 no-drift) · **Doc pool:** 8 chunks

## E1: Method Comparison Matrix

| Method | TP | FP | TN | FN | Precision [95% CI] | Recall [95% CI] | F1 | LLM calls | Tokens in/out | s/case |
|---|---:|---:|---:|---:|---|---|---:|---:|---|---:|
| **M1** Rules only (AST facts, no LLM) | 5 | 0 | 8 | 3 | 1.00 [0.57, 1.00] | 0.62 [0.31, 0.86] | 0.77 | 0 | 0/0 | 0.002 |
| **M2** LLM only (name-matched docs, no retrieval) | 6 | 0 | 8 | 2 | 1.00 [0.61, 1.00] | 0.75 [0.41, 0.93] | 0.86 | 16 | 9878/1252 | 2.371 |
| **M3** RAG + LLM (hybrid retrieval) | 6 | 0 | 8 | 2 | 1.00 [0.61, 1.00] | 0.75 [0.41, 0.93] | 0.86 | 42 | 24756/3770 | 10.394 |
| **M4** Hybrid judge (rules + RAG + LLM) | 6 | 0 | 8 | 2 | 1.00 [0.61, 1.00] | 0.75 [0.41, 0.93] | 0.86 | 42 | 25406/3264 | 2.99 |

### Correct predictions per mutation type

| Mutation | M1 | M2 | M3 | M4 |
|---|---:|---:|---:|---:|
| comment_whitespace | 4/4 | 4/4 | 4/4 | 4/4 |
| constant_changed | 0/1 | 0/1 | 0/1 | 0/1 |
| default_changed | 2/3 | 3/3 | 3/3 | 3/3 |
| exception_changed | 0/1 | 0/1 | 0/1 | 0/1 |
| local_rename | 4/4 | 4/4 | 4/4 | 4/4 |
| param_renamed | 3/3 | 3/3 | 3/3 | 3/3 |

## E2: Retrieval Comparison

Gold chunk ranking over a pool of 8 chunks · vector backend: dense (all-MiniLM-L6-v2 + FAISS)

| Retriever | Recall@1 | Recall@3 | MRR |
|---|---:|---:|---:|
| bm25 | 0.81 | 1.00 | 0.906 |
| vector | 0.88 | 1.00 | 0.927 |
| hybrid_rrf | 1.00 | 1.00 | 1.000 |

- Hybrid Recall@1 when the gold doc is a doc_file: 1.00 (n=6)

- Hybrid Recall@1 when the gold doc is a docstring: 1.00 (n=10)

## Label audit (needs human review)

1 DRIFT case(s) have a gold doc that contains none of the identifiers or values the mutation removed, so the doc text alone cannot confirm the drift. They are still scored above.

| Case | Mutation | Removed by the mutation | Gold doc |
|---|---|---|---|
| CASE-018 | exception_changed | `TypeError` | View responses automatically default to HTTP status_code 200 when not supplied. |

---
Counts are small: one case moves recall by ~6-12 points, so differences of one or two cases are noise. Generated from the JSON next to this file by `docsync evaluate`.