# DocSync Prompt Engineering & Prompt Lab Report
**Date:** `2026-12-02T19:50:16.159948` | **Provider:** `ollama` | **Model:** `llama3.2:1b`

## 1. Summary of Prompt Engineering Experiments
| Evaluation Task | Metric Measured | Prompt V1 Score | Prompt V2 Score | Delta / Status |
|---|---|---:|---:|---:|
| **Docstring Completion** | Completeness (Params, Returns, Raises) | 1.00 | **1.00** | **+0.0%** |
| **Code Refactoring** | Syntactic Validity (`ast.parse`) | 0.0% | **100.0%** | **+100.0 pp** |
| **Code Explanation** | 3-Line Format Adherence | 0.0% | **87.5%** | **+87.5 pp** |
| **Drift Judge Reason** | Claim-by-Claim Verification | Unstructured | **Structured JSON** | Claim Verification |

## 2. Docstring Completion Breakdown by Function
| Function Symbol | V1 Completeness | V2 Completeness | Improvement |
|---|---:|---:|:---:|
| `fetch_data()` | 1.00 | 1.00 | `+0.00` |
| `test_client()` | 1.00 | 1.00 | `+0.00` |
| `send_from_directory()` | 1.00 | 1.00 | `+0.00` |
| `flash()` | 1.00 | 1.00 | `+0.00` |
| `url_for()` | 1.00 | 1.00 | `+0.00` |
| `make_response()` | 1.00 | 1.00 | `+0.00` |
| `select_jinja_autoescape()` | 1.00 | 1.00 | `+0.00` |
| `get_flashed_messages()` | 1.00 | 1.00 | `+0.00` |

## 3. Drift Judge V1 vs V2 Comparison
- **Prompt V1:** Single-turn freeform judgment with evidence citation.
- **Prompt V2:** Two-phase claim-by-claim verification (`SUPPORTED`, `CONTRADICTED`, `NOT_COVERED`) grounded by two few-shot worked examples from the demo repo.

---
> Generated automatically by DocSync Prompt Lab (`eval/prompt_lab.py`).