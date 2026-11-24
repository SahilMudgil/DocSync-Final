# DocSync Prompt Engineering & Prompt Lab Report
**Date:** `2026-11-24T12:51:26.472447` | **Provider:** `gemini` | **Model:** `gemini-3.5-flash-lite`

## 1. Summary of Prompt Engineering Experiments
| Evaluation Task | Metric Measured | Prompt V1 Score | Prompt V2 Score | Delta / Status |
|---|---|---:|---:|---:|
| **Docstring Completion** | Completeness (Params, Returns, Raises) | 0.94 | **1.00** | **+6.7%** |
| **Code Refactoring** | Syntactic Validity (`ast.parse`) | — | **100.0%** | Valid AST Code |
| **Code Explanation** | 3-Line Format Adherence | — | **100.0%** | Exact Specification |
| **Drift Judge Reason** | Claim-by-Claim Verification | Unstructured | **Structured JSON** | Claim Verification |

## 2. Docstring Completion Breakdown by Function
| Function Symbol | V1 Completeness | V2 Completeness | Improvement |
|---|---:|---:|:---:|
| `fetch_data()` | 1.00 | 1.00 | `+0.00` |
| `test_client()` | 0.50 | 1.00 | `+0.50` |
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