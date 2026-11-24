"""
Visual language of the dashboard: a small CSS layer on top of .streamlit/config.toml and HTML helpers.
Decision badges always carry their label as text, so colour is never the only signal (WCAG 1.4.1).
"""

from __future__ import annotations

import html

import streamlit as st

# Text colours are the light tints of each hue: all reach >= 7:1 on the #0b0d12 background.
DECISION_STYLE = {
    "DRIFT": ("#fca5a5", "rgba(248,113,113,.14)", "rgba(248,113,113,.45)"),
    "MATCH": ("#86efac", "rgba(74,222,128,.12)", "rgba(74,222,128,.40)"),
    "UNCERTAIN": ("#fcd34d", "rgba(251,191,36,.12)", "rgba(251,191,36,.40)"),
    "MODEL_ERROR": ("#cbd5e1", "rgba(148,163,184,.14)", "rgba(148,163,184,.40)"),
}
DECISION_ORDER = ["DRIFT", "UNCERTAIN", "MODEL_ERROR", "MATCH"]
DECISION_COLORS = {k: v[0] for k, v in DECISION_STYLE.items()}

CSS = """
<style>
:root { --ds-border:#262b36; --ds-surface:#12151c; --ds-muted:#9aa3b2; --ds-accent:#9aa2ff; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }
h1, h2, h3 { letter-spacing: -0.015em; }
h1 { font-size: 1.65rem !important; font-weight: 650 !important; }
h3 { font-size: 1.05rem !important; font-weight: 600 !important; }
[data-testid="stMetricValue"] { font-size: 1.6rem; font-weight: 600; }
[data-testid="stMetricLabel"] p { color: var(--ds-muted); font-size: .8rem; text-transform: uppercase;
  letter-spacing: .05em; }
.ds-sub { color: var(--ds-muted); margin: -0.6rem 0 1.1rem 0; font-size: .95rem; max-width: 70ch; }
.ds-badge { display:inline-block; padding: 1px 8px; border-radius: 999px; font-size: .72rem; font-weight: 650;
  letter-spacing: .04em; border: 1px solid; font-family: "Source Code Pro", monospace; white-space: nowrap; }
.ds-chip { display:inline-block; padding: 1px 8px; margin: 0 6px 4px 0; border-radius: 6px; font-size: .75rem;
  background: #181c25; border: 1px solid var(--ds-border); color: #cfd4de; font-family: "Source Code Pro", monospace; }
.ds-card { border: 1px solid var(--ds-border); background: var(--ds-surface); border-radius: 10px;
  padding: 14px 16px; margin-bottom: 10px; }
.ds-card .ds-k { color: var(--ds-muted); font-size: .75rem; text-transform: uppercase; letter-spacing: .05em; }
.ds-card .ds-v { font-size: 1.05rem; font-weight: 600; margin-top: 2px; }
.ds-lamp { display:flex; align-items:center; gap:8px; font-size:.85rem; margin: 2px 0; }
.ds-dot { width:8px; height:8px; border-radius:50%; flex: 0 0 8px; }
.ds-muted { color: var(--ds-muted); font-size: .85rem; }
.ds-evhead { font-family: "Source Code Pro", monospace; font-size: .78rem; color: var(--ds-muted); margin-bottom: 4px; }
.ds-evhead b { color: var(--ds-accent); }
.ds-flow { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin: 4px 0 8px 0; }
.ds-flow .ds-step { border:1px solid var(--ds-border); background: var(--ds-surface); border-radius: 8px;
  padding: 8px 10px; font-size:.85rem; max-width: 200px; }
.ds-flow .ds-step small { display:block; color: var(--ds-muted); font-size:.76rem; }
.ds-flow .ds-arrow { color: var(--ds-muted); }
[data-testid="stSidebarNav"] a span { font-size: .92rem; }
[data-testid="stExpander"] details { border-color: var(--ds-border); }
#MainMenu, footer, [data-testid="stDeployButton"] { visibility: hidden; }
</style>
"""


def inject_css() -> None:
    st.html(CSS)


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def badge(decision: str) -> str:
    fg, bg, border = DECISION_STYLE.get(decision, DECISION_STYLE["MODEL_ERROR"])
    return f'<span class="ds-badge" style="color:{fg};background:{bg};border-color:{border}">{esc(decision)}</span>'


def chips(values: dict[str, object] | list[str]) -> str:
    items = values.items() if isinstance(values, dict) else ((v, None) for v in values)
    return "".join(f'<span class="ds-chip">{esc(k)}{"" if v is None else " #" + esc(v)}</span>' for k, v in items)


def page_header(title: str, subtitle: str) -> None:
    st.title(title)
    st.html(f'<div class="ds-sub">{esc(subtitle)}</div>')


def card(label: str, value: str, note: str = "") -> str:
    extra = f'<div class="ds-muted">{esc(note)}</div>' if note else ""
    return f'<div class="ds-card"><div class="ds-k">{esc(label)}</div><div class="ds-v">{esc(value)}</div>{extra}</div>'


def lamp(label: str, state: str, detail: str) -> str:
    """state: ok | warn | down. The word after the label repeats the state for colour-blind readers."""
    color = {"ok": "#4ade80", "warn": "#fbbf24", "down": "#f87171"}[state]
    return (f'<div class="ds-lamp"><span class="ds-dot" style="background:{color}"></span>'
            f'<span><b>{esc(label)}</b> <span class="ds-muted">{esc(detail)}</span></span></div>')
