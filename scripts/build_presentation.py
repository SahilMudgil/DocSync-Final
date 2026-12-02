"""
Build the CSE 4011 Final Project Presentation (docs/submissions/A3_Presentation.pptx).
Uses only verified facts and numbers from the repository and observed tool runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PPTX = REPO_ROOT / "docs" / "submissions" / "A3_Presentation.pptx"

BG_DARK = RGBColor(11, 13, 18)
CARD_BG = RGBColor(20, 24, 33)
ACCENT = RGBColor(85, 96, 214)
ACCENT_LIGHT = RGBColor(154, 162, 255)
TEXT_MAIN = RGBColor(230, 232, 238)
TEXT_MUTED = RGBColor(148, 163, 184)
GREEN = RGBColor(74, 222, 128)


def _style_bg(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def _add_header(slide, title: str, subtitle: str = "") -> None:
    box = slide.shapes.add_textbox(Inches(0.7), Inches(0.45), Inches(11.9), Inches(1.1))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = TEXT_MAIN
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(15)
        p2.font.color.rgb = ACCENT_LIGHT


def _add_bullets(slide, items: list[str], top: float = 1.75, font_size: int = 18) -> None:
    box = slide.shapes.add_textbox(Inches(0.8), Inches(top), Inches(11.7), Inches(5.2))
    tf = box.text_frame
    tf.word_wrap = True
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.text = f"•  {item}"
        p.space_after = Pt(12)
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT_MAIN


def _add_table(slide, headers: list[str], rows: list[list[str]], top: float = 1.9, height: float = 4.0) -> None:
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(0.7), Inches(top), Inches(11.9), Inches(height))
    table = shape.table
    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT
        p = cell.text_frame.paragraphs[0]
        p.text = h
        p.font.bold = True
        p.font.size = Pt(14)
        p.font.color.rgb = TEXT_MAIN
    for r, row in enumerate(rows, start=1):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = CARD_BG
            p = cell.text_frame.paragraphs[0]
            p.text = val
            p.font.size = Pt(13)
            p.font.color.rgb = TEXT_MAIN


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    _style_bg(s1)
    box = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(3.8))
    tf = box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "DocSync"
    p.font.size = Pt(52)
    p.font.bold = True
    p.font.color.rgb = TEXT_MAIN
    p2 = tf.add_paragraph()
    p2.text = "Evidence-Grounded Documentation Drift Detection & Repair in CI/CD"
    p2.font.size = Pt(24)
    p2.font.color.rgb = ACCENT_LIGHT
    p2.space_before = Pt(12)
    p3 = tf.add_paragraph()
    p3.text = "CSE 4011: Intelligent Developer Tools and AI DevOps Workflows  |  BML Munjal University (2026–27)"
    p3.font.size = Pt(16)
    p3.font.color.rgb = TEXT_MUTED
    p3.space_before = Pt(28)

    # Slide 2: Problem & Motivation
    s2 = prs.slides.add_slide(blank)
    _style_bg(s2)
    _add_header(s2, "Problem Statement & Motivation", "Code evolves faster than documentation")
    _add_bullets(s2, [
        ("Pull requests modify defaults, rename parameters, and alter raised exceptions while READMEs "
         "and docstrings silently go stale."),
        ("Standard linters check formatting and syntax — they cannot verify whether documentation "
         "claims match code behavior."),
        "Blind LLM rewrites risk hallucinating behavior or breaking valid docs.",
        ("Goal: Detect drift with cited evidence, propose git-applicable doc-only patches, and "
         "automate checks in CI/CD."),
    ])

    # Slide 3: End-to-End Architecture
    s3 = prs.slides.add_slide(blank)
    _style_bg(s3)
    _add_header(s3, "System Architecture", "From git diff to verified documentation patch")
    _add_bullets(s3, [
        ("1. Ingest (AST + Git): git diff -U0 + Python ast contract fingerprint "
         "(skips comment/format-only edits)."),
        ("2. Hybrid Retrieval (RRF k=60): Fuses BM25, MiniLM + FAISS (or ChromaDB), "
         "and caller search (local / Sourcegraph)."),
        "3. Fenced Evidence Pack: E1 old code, E2 new code, E3+ callers, D1 doc chunk fenced in <<< ... >>>.",
        ("4. Guarded Judge: Fast mode uses AST rules; Full mode combines AST rules + Gemini / Ollama "
         "(LLM cannot overrule proven drift)."),
        ("5. Safe Repair & Output: Unified diff checked with git apply --check; PR comments, "
         "inline annotations, Sweep issues, Streamlit UI."),
    ], font_size=17)

    # Slide 4: Course Tooling Integration (CSE 4011)
    s4 = prs.slides.add_slide(blank)
    _style_bg(s4)
    _add_header(s4, "CSE 4011 AI DevOps Toolchain Integration", "Aligned across CO1, CO2, and CO3")
    _add_table(s4, ["Course Area", "DocSync Implementation", "Module / File"], [
        ["Prompt Engineering", "V1 vs V2 comparison (Docstrings, Refactor, Explain, Drift Judge)",
         "docsync/eval/prompt_lab.py"],
        ["RAG & Vector DBs", "Custom Hybrid RRF (FAISS) + LangChain LCEL & ChromaDB engine",
         "docsync/rag/langchain_bot.py"],
        ["Code Search", "LocalSearchProvider + Sourcegraph GraphQL + Docker Compose profile",
         "docsync/retrieval/code_search.py"],
        ["AI Test Generation", "Documentation-grounded pytest generator with AST & coverage check",
         "docsync/testgen.py"],
        ["CI/CD & Remediation", "GitHub Actions PR gate, inline annotations & Sweep.dev issue bot",
         ".github/workflows/docsync-pr.yml"],
        ["Web App & Cloud", "7-view Streamlit dashboard + Dockerfile + Azure Container Apps",
         "dashboard/streamlit_app.py"],
    ], height=4.4)

    # Slide 5: Evaluation Results (E1 & E2)
    s5 = prs.slides.add_slide(blank)
    _style_bg(s5)
    _add_header(s5, "Benchmark Evaluation (E1 & E2)", "16 test cases (seed 42) from docs/evaluation.md")
    _add_table(s5, ["Configuration", "Precision", "Recall", "F1", "Key Finding"], [
        ["M1: AST Rules Only (fast mode)", "1.00", "0.62", "0.77", "Zero LLM calls, 0.002 s/case"],
        ["M4: Hybrid Judge (Gemini 3.5 Flash-Lite)", "1.00", "0.75", "0.86",
         "Zero false positives, cited evidence"],
        ["M2/M3: Small Local LLM Alone (qwen2.5-coder:3b)", "0.67", "0.25", "0.36",
         "Misses subtle parameter/default drift"],
        ["M4: Hybrid Judge (qwen2.5-coder:3b + AST)", "0.88", "0.88", "0.88",
         "AST rules rescue small local model"],
        ["E2 Retrieval: Hybrid RRF (BM25 + MiniLM/FAISS)", "R@1: 1.00", "R@3: 1.00", "MRR: 1.00",
         "Outperforms BM25 (0.81) & dense (0.88)"],
    ], height=3.8)

    # Slide 6: Live Verification & Test Generation
    s6 = prs.slides.add_slide(blank)
    _style_bg(s6)
    _add_header(s6, "Live Verification & AI Test Generation", "Observed outputs on local workspace")
    bullets_6 = [
        "Offline Suite: ruff check passed with 0 errors; pytest -q passed 101/101 tests.",
        ("AI Test Generator (docsync gen-tests): Generated 6 pytest cases for "
         "examples/demo_project/client.py via Gemini — 6/6 passed in 0.14 s with 100% coverage."),
        ("LangChain + ChromaDB Q&A (docsync ask --rag-engine langchain): Answered architecture "
         "queries with exact file:line citations."),
        "Live Streamlit Dashboard: 7 interactive views running on http://localhost:8501.",
    ]
    latest_pl = REPO_ROOT / "experiments" / "results" / "latest_prompt_lab.json"
    if latest_pl.is_file():
        try:
            pl = json.loads(latest_pl.read_text(encoding="utf-8"))
            s = pl.get("summary", {})
            bullets_6.append(
                f"Latest Prompt Lab ({pl.get('provider')}:{pl.get('model')}): "
                f"Docstring V1={s.get('docstring_completeness_v1')} -> V2={s.get('docstring_completeness_v2')}, "
                f"Refactor V2={s.get('refactor_compilation_rate_v2', 0)*100:.0f}%, "
                f"Explain V2={s.get('explanation_format_adherence_v2', 0)*100:.0f}%."
            )
        except Exception:
            pass
    _add_bullets(s6, bullets_6)

    # Slide 7: Ethics, Limitations & Future Work
    s7 = prs.slides.add_slide(blank)
    _style_bg(s7)
    _add_header(s7, "Responsible AI, Limitations & Future Work", "From docs/ethics_limitations.md")
    _add_bullets(s7, [
        "Human-in-the-Loop: DocSync proposes unified diffs; never auto-merges or executes doc code snippets.",
        ("Prompt Injection Guard: Repo content fenced in <<< ... >>>; "
         "AST-proven drift cannot be overruled by LLM."),
        ("Privacy Mode: Local Ollama (--provider ollama) or offline fast mode (--mode fast) "
         "keeps private code on-device."),
        ("Limitations & Next Steps: Expand beyond Python (tree-sitter), add multi-reviewer "
         "verification in review.csv, and validate live Sweep.dev PR runs."),
    ])

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    return OUT_PPTX


if __name__ == "__main__":
    path = build_presentation()
    print(f"Presentation written to {path}")
