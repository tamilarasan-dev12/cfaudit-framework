"""Reusable UI shell helpers for Streamlit governance workflows."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from html import escape
import time
from typing import Any, Iterable, Iterator, Sequence
from uuid import uuid4

import streamlit as st


MODULE_REGISTRY: tuple[dict[str, str], ...] = (
    {"code": "SYS-000", "name": "Control Center", "path": "app.py", "icon": "🧭", "status": "ok"},
    {"code": "MOD-101", "name": "Model Audit", "path": "pages/01_model_audit.py", "icon": "📊", "status": "ok"},
    {"code": "MOD-102", "name": "Multimodal Audit", "path": "pages/02_multimodal_audit.py", "icon": "🧠", "status": "warn"},
    {"code": "MOD-103", "name": "Causal Analysis", "path": "pages/03_causal_analysis.py", "icon": "🔍", "status": "ok"},
    {"code": "MOD-104", "name": "Fairness Dashboard", "path": "pages/04_fairness_dashboard.py", "icon": "⚖", "status": "risk"},
    {"code": "MOD-105", "name": "API Preview", "path": "pages/05_api_preview.py", "icon": "🛡", "status": "ok"},
    {"code": "DOC-201", "name": "Documentation", "path": "pages/06_documentation.py", "icon": "🧱", "status": "ok"},
    {"code": "DOC-202", "name": "Project Roadmap", "path": "pages/07_project_roadmap.py", "icon": "🗺", "status": "ok"},
)


def _theme_tokens(dark_mode: bool) -> dict[str, str]:
    if dark_mode:
        return {
            "bg": "#0A1220",
            "bg_glow_a": "rgba(37,99,235,0.24)",
            "bg_glow_b": "rgba(8,145,178,0.18)",
            "panel": "#111D30",
            "panel_alt": "#16263C",
            "ink": "#E6EDF7",
            "muted": "#93A3B8",
            "line": "#27354A",
            "line_strong": "#3A4A65",
            "primary": "#2563EB",
            "secondary": "#0891B2",
            "success": "#0E9F6E",
            "warning": "#D97706",
            "danger": "#DC2626",
            "shadow": "rgba(2, 8, 20, 0.56)",
        }
    return {
        "bg": "#EEF3F8",
        "bg_glow_a": "rgba(37,99,235,0.15)",
        "bg_glow_b": "rgba(8,145,178,0.08)",
        "panel": "#FFFFFF",
        "panel_alt": "#F5F8FC",
        "ink": "#102236",
        "muted": "#5D7188",
        "line": "#D8E1EC",
        "line_strong": "#B8C6D8",
        "primary": "#1D4ED8",
        "secondary": "#0F766E",
        "success": "#0E9F6E",
        "warning": "#D97706",
        "danger": "#DC2626",
        "shadow": "rgba(15, 23, 42, 0.12)",
    }


def _theme_css(dark_mode: bool) -> str:
    t = _theme_tokens(dark_mode)
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');

:root {{
  --cf-bg: {t["bg"]};
  --cf-bg-glow-a: {t["bg_glow_a"]};
  --cf-bg-glow-b: {t["bg_glow_b"]};
  --cf-panel: {t["panel"]};
  --cf-panel-alt: {t["panel_alt"]};
  --cf-ink: {t["ink"]};
  --cf-muted: {t["muted"]};
  --cf-line: {t["line"]};
  --cf-line-strong: {t["line_strong"]};
  --cf-primary: {t["primary"]};
  --cf-secondary: {t["secondary"]};
  --cf-success: {t["success"]};
  --cf-warning: {t["warning"]};
  --cf-danger: {t["danger"]};
  --cf-shadow: {t["shadow"]};
  --cf-radius-md: 12px;
  --cf-radius-lg: 18px;
  --cf-radius-xl: 22px;
}}

.stApp {{
  background:
    radial-gradient(circle at 8% 6%, var(--cf-bg-glow-a) 0%, transparent 31%),
    radial-gradient(circle at 88% 8%, var(--cf-bg-glow-b) 0%, transparent 36%),
    repeating-linear-gradient(
      0deg,
      transparent 0,
      transparent 38px,
      color-mix(in srgb, var(--cf-line) 14%, transparent) 39px,
      color-mix(in srgb, var(--cf-line) 14%, transparent) 40px
    ),
    var(--cf-bg);
  color: var(--cf-ink);
  font-family: "Manrope", "Segoe UI", sans-serif;
  letter-spacing: 0.002em;
}}

[data-testid="stAppViewContainer"] {{
  animation: cf-fade-in 300ms ease-out;
}}

@keyframes cf-fade-in {{
  from {{ opacity: 0; transform: translateY(10px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}

[data-testid="stMainBlockContainer"] {{
  max-width: 1500px;
  padding-top: 1rem;
  padding-left: 1.1rem;
  padding-right: 1.1rem;
  padding-bottom: 2rem;
}}

[data-testid="stHeader"] {{
  background: color-mix(in srgb, var(--cf-bg) 95%, var(--cf-primary) 5%);
  border-bottom: 1px solid var(--cf-line);
  backdrop-filter: blur(4px);
}}

[data-testid="stSidebar"] {{
  background: color-mix(in srgb, var(--cf-bg) 91%, var(--cf-primary) 9%);
  border-right: 1px solid var(--cf-line);
  box-shadow: inset -1px 0 0 var(--cf-line);
}}

[data-testid="stSidebarContent"] {{
  padding-top: 0.85rem;
}}

h1, h2, h3, h4 {{
  color: var(--cf-ink) !important;
  font-family: "Manrope", "Segoe UI", sans-serif !important;
  font-weight: 700 !important;
  letter-spacing: 0.01em;
}}

h1 {{
  font-size: 1.4rem !important;
}}

p, li, label, .stMarkdown, .stText, .stCaption, .stCode {{
  color: var(--cf-ink);
}}

.stCaption {{
  color: var(--cf-muted) !important;
}}

div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div,
textarea,
[data-testid="stNumberInput"] input {{
  border-radius: var(--cf-radius-md) !important;
  border: 1px solid var(--cf-line-strong) !important;
  background: var(--cf-panel) !important;
  box-shadow: 0 1px 0 rgba(15, 23, 42, 0.03);
}}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within,
textarea:focus,
[data-testid="stNumberInput"] input:focus {{
  border-color: color-mix(in srgb, var(--cf-primary) 58%, var(--cf-line-strong) 42%) !important;
  box-shadow: 0 0 0 3px color-mix(in srgb, var(--cf-primary) 20%, transparent) !important;
}}

.stButton > button,
.stDownloadButton > button,
[data-testid="baseButton-secondary"],
[data-testid="baseButton-primary"] {{
  border-radius: 11px !important;
  border: 1px solid var(--cf-line-strong) !important;
  background: var(--cf-panel) !important;
  color: var(--cf-ink) !important;
  font-weight: 700 !important;
  transition: transform 140ms ease, box-shadow 180ms ease, border-color 180ms ease;
}}

.stButton > button:hover,
.stDownloadButton > button:hover,
[data-testid="baseButton-secondary"]:hover,
[data-testid="baseButton-primary"]:hover {{
  transform: translateY(-1px);
  border-color: color-mix(in srgb, var(--cf-primary) 46%, var(--cf-line-strong) 54%) !important;
  box-shadow: 0 8px 18px color-mix(in srgb, var(--cf-shadow) 70%, transparent) !important;
}}

[data-testid="baseButton-primary"],
.stButton > button[kind="primary"] {{
  background: linear-gradient(
    120deg,
    color-mix(in srgb, var(--cf-primary) 90%, black 10%) 0%,
    color-mix(in srgb, var(--cf-secondary) 75%, var(--cf-primary) 25%) 100%
  ) !important;
  color: #F8FAFC !important;
  border-color: color-mix(in srgb, var(--cf-primary) 72%, var(--cf-line-strong) 28%) !important;
}}

div[data-testid="stVerticalBlockBorderWrapper"] {{
  border: 1px solid var(--cf-line) !important;
  border-radius: var(--cf-radius-lg) !important;
  background: var(--cf-panel) !important;
  box-shadow: 0 14px 30px var(--cf-shadow) !important;
  transition: transform 140ms ease, box-shadow 220ms ease;
}}

div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
  transform: translateY(-1px);
  box-shadow: 0 18px 32px color-mix(in srgb, var(--cf-shadow) 88%, transparent) !important;
}}

[data-baseweb="tab-list"] {{
  background: color-mix(in srgb, var(--cf-panel-alt) 78%, var(--cf-panel) 22%);
  border: 1px solid var(--cf-line);
  border-radius: var(--cf-radius-md);
  padding: 0.28rem;
}}

button[data-baseweb="tab"] {{
  border-radius: 9px !important;
  font-weight: 700 !important;
  color: var(--cf-muted) !important;
}}

button[data-baseweb="tab"][aria-selected="true"] {{
  color: var(--cf-ink) !important;
  background: color-mix(in srgb, var(--cf-primary) 16%, var(--cf-panel) 84%) !important;
}}

details[data-testid="stExpander"] {{
  border-radius: var(--cf-radius-md) !important;
  border: 1px solid var(--cf-line) !important;
  background: color-mix(in srgb, var(--cf-panel-alt) 84%, var(--cf-panel) 16%) !important;
}}

[data-testid="metric-container"] {{
  border: 1px solid var(--cf-line);
  border-radius: var(--cf-radius-md);
  background: color-mix(in srgb, var(--cf-panel-alt) 86%, var(--cf-panel) 14%);
  padding: 0.6rem 0.75rem;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.22);
}}

[data-testid="metric-container"] label {{
  color: var(--cf-muted) !important;
  font-size: 0.75rem !important;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}}

[data-testid="stDataFrame"] {{
  border-radius: var(--cf-radius-md);
  border: 1px solid var(--cf-line);
  overflow: hidden;
}}

[data-testid="stAlert"] {{
  border-radius: var(--cf-radius-md);
  border: 1px solid var(--cf-line);
  background: color-mix(in srgb, var(--cf-panel-alt) 82%, var(--cf-panel) 18%);
}}

.cf-top-nav {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.5rem;
  padding: 0.78rem 0.92rem;
  border-radius: var(--cf-radius-lg);
  border: 1px solid var(--cf-line);
  background: linear-gradient(
    100deg,
    color-mix(in srgb, var(--cf-primary) 14%, var(--cf-panel) 86%) 0%,
    color-mix(in srgb, var(--cf-secondary) 7%, var(--cf-panel) 93%) 56%,
    var(--cf-panel) 100%
  );
  box-shadow: 0 12px 24px var(--cf-shadow);
}}

.cf-nav-project {{
  font-size: 1.03rem;
  font-weight: 800;
  margin-right: 0.2rem;
}}

.cf-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.28rem;
  border-radius: 999px;
  border: 1px solid var(--cf-line-strong);
  background: var(--cf-panel-alt);
  font-size: 0.75rem;
  padding: 0.18rem 0.6rem;
  font-family: "IBM Plex Mono", "Consolas", monospace;
}}

.cf-risk-low {{
  color: var(--cf-success);
  border-color: color-mix(in srgb, var(--cf-success) 60%, var(--cf-line) 40%);
}}

.cf-risk-moderate {{
  color: var(--cf-warning);
  border-color: color-mix(in srgb, var(--cf-warning) 64%, var(--cf-line) 36%);
}}

.cf-risk-high {{
  color: var(--cf-danger);
  border-color: color-mix(in srgb, var(--cf-danger) 64%, var(--cf-line) 36%);
}}

.cf-shell {{
  border: 1px solid var(--cf-line);
  border-radius: var(--cf-radius-xl);
  background: linear-gradient(
    165deg,
    color-mix(in srgb, var(--cf-primary) 6%, var(--cf-panel) 94%) 0%,
    var(--cf-panel) 72%
  );
  padding: 1rem 1.1rem;
  margin-top: 0.78rem;
  margin-bottom: 0.92rem;
  box-shadow: 0 14px 30px var(--cf-shadow);
}}

.cf-shell-label {{
  text-transform: uppercase;
  font-size: 0.69rem;
  font-family: "IBM Plex Mono", "Consolas", monospace;
  letter-spacing: 0.1em;
  color: var(--cf-muted);
  margin-bottom: 0.24rem;
}}

.cf-shell-title {{
  font-size: 1.2rem;
  font-weight: 800;
  margin-bottom: 0.32rem;
}}

.cf-shell-subtitle {{
  color: var(--cf-muted);
  line-height: 1.45;
  font-size: 0.9rem;
}}

.cf-meta-grid {{
  display: grid;
  grid-template-columns: repeat(4, minmax(170px, 1fr));
  gap: 0.5rem;
  margin-top: 0.8rem;
}}

.cf-meta-item {{
  border-top: 1px solid var(--cf-line);
  padding-top: 0.46rem;
}}

.cf-meta-key {{
  text-transform: uppercase;
  font-size: 0.68rem;
  font-family: "IBM Plex Mono", "Consolas", monospace;
  letter-spacing: 0.06em;
  color: var(--cf-muted);
}}

.cf-meta-value {{
  font-size: 0.83rem;
  margin-top: 0.12rem;
}}

.cf-divider {{
  border-bottom: 1px solid var(--cf-line);
  margin: 0.6rem 0 0.75rem;
}}

.cf-section-title {{
  font-size: 0.92rem;
  font-weight: 800;
  letter-spacing: 0.02em;
  text-transform: uppercase;
}}

.cf-section-code {{
  color: var(--cf-muted);
  font-family: "IBM Plex Mono", "Consolas", monospace;
  font-size: 0.72rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}}

.cf-card-head {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.55rem;
  margin-bottom: 0.6rem;
}}

.cf-card-title {{
  font-weight: 800;
  font-size: 0.92rem;
  letter-spacing: 0.01em;
}}

.cf-note {{
  border: 1px solid var(--cf-line);
  background: color-mix(in srgb, var(--cf-panel-alt) 88%, var(--cf-panel) 12%);
  border-radius: var(--cf-radius-md);
  padding: 0.62rem 0.76rem;
  margin-bottom: 0.65rem;
  font-size: 0.88rem;
}}

.cf-sidebar-block {{
  border: 1px solid var(--cf-line);
  border-radius: var(--cf-radius-md);
  background: color-mix(in srgb, var(--cf-panel-alt) 78%, var(--cf-panel) 22%);
  padding: 0.66rem 0.76rem;
  margin-bottom: 0.65rem;
}}

.cf-sidebar-title {{
  font-size: 0.72rem;
  font-family: "IBM Plex Mono", "Consolas", monospace;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--cf-muted);
  margin-bottom: 0.18rem;
}}

.cf-sidebar-value {{
  font-size: 0.84rem;
  margin-bottom: 0.14rem;
}}

.cf-token {{
  display: inline-flex;
  align-items: center;
  margin-right: 0.3rem;
  margin-bottom: 0.3rem;
  padding: 0.1rem 0.5rem;
  border: 1px solid var(--cf-line-strong);
  border-radius: 999px;
  font-size: 0.74rem;
  font-family: "IBM Plex Mono", "Consolas", monospace;
  letter-spacing: 0.02em;
  background: color-mix(in srgb, var(--cf-panel-alt) 86%, var(--cf-panel) 14%);
}}

.cf-token-ok {{
  color: var(--cf-success);
  border-color: color-mix(in srgb, var(--cf-success) 60%, var(--cf-line) 40%);
}}

.cf-token-warn {{
  color: var(--cf-warning);
  border-color: color-mix(in srgb, var(--cf-warning) 65%, var(--cf-line) 35%);
}}

.cf-token-risk {{
  color: var(--cf-danger);
  border-color: color-mix(in srgb, var(--cf-danger) 65%, var(--cf-line) 35%);
}}

.cf-kv-table {{
  width: 100%;
  border-collapse: collapse;
  margin-bottom: 0.45rem;
  font-size: 0.86rem;
}}

.cf-kv-table th,
.cf-kv-table td {{
  text-align: left;
  border-bottom: 1px solid var(--cf-line);
  padding: 0.46rem 0.36rem;
}}

.cf-kv-table th {{
  font-size: 0.7rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--cf-muted);
  font-family: "IBM Plex Mono", "Consolas", monospace;
}}

.cf-metric-dominant {{
  border: 1px solid var(--cf-line);
  border-left: 5px solid var(--cf-primary);
  border-radius: var(--cf-radius-lg);
  background: color-mix(in srgb, var(--cf-panel-alt) 90%, var(--cf-panel) 10%);
  padding: 0.72rem 0.92rem;
  margin-bottom: 0.65rem;
}}

.cf-metric-kicker {{
  font-size: 0.76rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--cf-muted);
  font-family: "IBM Plex Mono", "Consolas", monospace;
}}

.cf-metric-dominant-value {{
  font-size: 1.74rem;
  line-height: 1.1;
  font-weight: 800;
  margin-top: 0.2rem;
}}

.cf-metric-footnote {{
  margin-top: 0.2rem;
  font-size: 0.78rem;
  color: var(--cf-muted);
}}

.cf-metric-card {{
  border: 1px solid var(--cf-line);
  border-radius: var(--cf-radius-md);
  background: color-mix(in srgb, var(--cf-panel-alt) 88%, var(--cf-panel) 12%);
  padding: 0.5rem 0.62rem;
  margin-bottom: 0.55rem;
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.2);
}}

.cf-metric-key {{
  font-size: 0.75rem;
  color: var(--cf-muted);
  font-family: "IBM Plex Mono", "Consolas", monospace;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}}

.cf-metric-value {{
  margin-top: 0.1rem;
  font-size: 1.2rem;
  line-height: 1.12;
  font-weight: 800;
}}

.cf-metric-good {{
  border-left: 4px solid var(--cf-success);
}}

.cf-metric-warn {{
  border-left: 4px solid var(--cf-warning);
}}

.cf-metric-risk {{
  border-left: 4px solid var(--cf-danger);
}}

.cf-status-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-top: 0.6rem;
}}

.cf-status-chip {{
  display: inline-flex;
  align-items: center;
  gap: 0.28rem;
  font-size: 0.75rem;
  border-radius: 999px;
  border: 1px solid var(--cf-line);
  background: color-mix(in srgb, var(--cf-panel-alt) 86%, var(--cf-panel) 14%);
  padding: 0.17rem 0.52rem;
}}

.cf-log {{
  border: 1px solid var(--cf-line);
  border-radius: var(--cf-radius-md);
  background: color-mix(in srgb, var(--cf-panel-alt) 68%, var(--cf-panel) 32%);
}}

.cf-log-row {{
  padding: 0.5rem 0.65rem;
  border-bottom: 1px solid var(--cf-line);
  display: grid;
  grid-template-columns: 2.25fr 1fr;
  gap: 0.5rem;
  align-items: start;
}}

.cf-log-row:last-child {{
  border-bottom: none;
}}

.cf-log-main {{
  font-size: 0.84rem;
}}

.cf-log-meta {{
  color: var(--cf-muted);
  font-family: "IBM Plex Mono", "Consolas", monospace;
  font-size: 0.73rem;
  text-align: right;
}}

.cf-log-level {{
  font-family: "IBM Plex Mono", "Consolas", monospace;
  font-size: 0.74rem;
  border-radius: 999px;
  padding: 0.05rem 0.4rem;
  margin-right: 0.35rem;
  border: 1px solid var(--cf-line);
}}

.cf-log-level-info {{
  color: var(--cf-success);
  border-color: color-mix(in srgb, var(--cf-success) 60%, var(--cf-line) 40%);
}}

.cf-log-level-warn {{
  color: var(--cf-warning);
  border-color: color-mix(in srgb, var(--cf-warning) 60%, var(--cf-line) 40%);
}}

.cf-log-level-risk {{
  color: var(--cf-danger);
  border-color: color-mix(in srgb, var(--cf-danger) 60%, var(--cf-line) 40%);
}}

.cf-footer {{
  margin-top: 0.8rem;
  border-top: 1px solid var(--cf-line);
  padding-top: 0.62rem;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.4rem;
  color: var(--cf-muted);
  font-size: 0.78rem;
  font-family: "IBM Plex Mono", "Consolas", monospace;
}}

.cf-module-row {{
  display: flex;
  align-items: center;
  gap: 0.52rem;
  margin-bottom: 0.4rem;
}}

.cf-progress-ring {{
  --cf-progress: 0;
  width: 35px;
  height: 35px;
  border-radius: 50%;
  display: grid;
  place-items: center;
  background:
    radial-gradient(var(--cf-panel) 55%, transparent 56%),
    conic-gradient(var(--cf-primary) calc(var(--cf-progress) * 1%), var(--cf-line) 0);
  border: 1px solid var(--cf-line-strong);
  font-size: 0.61rem;
  font-family: "IBM Plex Mono", "Consolas", monospace;
  color: var(--cf-ink);
}}

.cf-module-label {{
  font-size: 0.8rem;
  font-weight: 700;
}}

.cf-terminal {{
  border: 1px solid var(--cf-line);
  border-radius: var(--cf-radius-md);
  background: color-mix(in srgb, #051224 88%, var(--cf-panel) 12%);
  padding: 0.58rem 0.67rem;
  max-height: 300px;
  overflow-y: auto;
}}

.cf-terminal-line {{
  font-family: "IBM Plex Mono", "Consolas", monospace;
  font-size: 0.74rem;
  color: #D1FAE5;
  white-space: pre-wrap;
  line-height: 1.45;
  border-bottom: 1px dashed rgba(148, 163, 184, 0.2);
  padding: 0.26rem 0;
  opacity: 0;
  animation: cf-type-line 350ms ease-out forwards;
}}

.cf-terminal-line:last-child {{
  border-bottom: none;
}}

@keyframes cf-type-line {{
  from {{ opacity: 0; transform: translateY(2px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}

.cf-workflow {{
  display: grid;
  grid-template-columns: repeat(5, minmax(140px, 1fr));
  gap: 0.58rem;
  margin-bottom: 0.6rem;
}}

.cf-stage {{
  border: 1px solid var(--cf-line);
  border-radius: var(--cf-radius-md);
  background: color-mix(in srgb, var(--cf-panel-alt) 88%, var(--cf-panel) 12%);
  padding: 0.55rem 0.58rem;
}}

.cf-stage-kicker {{
  font-size: 0.66rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-family: "IBM Plex Mono", "Consolas", monospace;
  color: var(--cf-muted);
}}

.cf-stage-title {{
  margin-top: 0.18rem;
  font-size: 0.81rem;
  font-weight: 700;
}}

.cf-stage-sub {{
  margin-top: 0.12rem;
  font-size: 0.73rem;
  color: var(--cf-muted);
  line-height: 1.34;
}}

.cf-stage-done {{
  border-color: color-mix(in srgb, var(--cf-success) 58%, var(--cf-line) 42%);
  background: color-mix(in srgb, var(--cf-success) 9%, var(--cf-panel-alt) 91%);
}}

.cf-stage-active {{
  border-color: color-mix(in srgb, var(--cf-primary) 64%, var(--cf-line) 36%);
  background: color-mix(in srgb, var(--cf-primary) 12%, var(--cf-panel-alt) 88%);
}}

.cf-stage-pending {{
  opacity: 0.92;
}}

.cf-gates {{
  display: grid;
  grid-template-columns: repeat(2, minmax(160px, 1fr));
  gap: 0.4rem;
}}

.cf-gate {{
  border: 1px solid var(--cf-line);
  border-radius: 11px;
  padding: 0.4rem 0.54rem;
  font-size: 0.77rem;
  background: color-mix(in srgb, var(--cf-panel-alt) 88%, var(--cf-panel) 12%);
}}

.cf-gate-ok {{
  border-color: color-mix(in srgb, var(--cf-success) 58%, var(--cf-line) 42%);
}}

.cf-gate-pending {{
  border-color: color-mix(in srgb, var(--cf-warning) 58%, var(--cf-line) 42%);
}}

@media (max-width: 1220px) {{
  .cf-workflow {{
    grid-template-columns: repeat(3, minmax(130px, 1fr));
  }}
  .cf-meta-grid {{
    grid-template-columns: repeat(2, minmax(160px, 1fr));
  }}
}}

@media (max-width: 760px) {{
  [data-testid="stMainBlockContainer"] {{
    padding-left: 0.7rem;
    padding-right: 0.7rem;
  }}
  .cf-top-nav {{
    padding: 0.7rem 0.72rem;
  }}
  .cf-nav-project {{
    width: 100%;
    margin-bottom: 0.12rem;
  }}
  .cf-meta-grid {{
    grid-template-columns: 1fr;
  }}
  .cf-workflow {{
    grid-template-columns: 1fr;
  }}
  .cf-gates {{
    grid-template-columns: 1fr;
  }}
  .cf-log-row {{
    grid-template-columns: 1fr;
  }}
  .cf-log-meta {{
    text-align: left;
  }}
}}
</style>
"""


def _normalize_risk(level: str) -> str:
    key = str(level).strip().lower()
    if key in {"low", "green", "ok"}:
        return "low"
    if key in {"moderate", "medium", "warning", "warn", "yellow"}:
        return "moderate"
    if key in {"high", "critical", "risk", "red"}:
        return "high"
    return "moderate"


def _risk_label(level: str) -> str:
    normalized = _normalize_risk(level)
    return {"low": "Low", "moderate": "Moderate", "high": "High"}[normalized]


def _session_state() -> dict[str, Any]:
    if "cf_session_id" not in st.session_state:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
        st.session_state["cf_session_id"] = f"CFA-{stamp}-{uuid4().hex[:6].upper()}"
    if "cf_session_started_utc" not in st.session_state:
        st.session_state["cf_session_started_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if "cf_exec_counter" not in st.session_state:
        st.session_state["cf_exec_counter"] = 0
    if "cf_exec_log" not in st.session_state:
        st.session_state["cf_exec_log"] = []
    if "cf_dark_mode" not in st.session_state:
        st.session_state["cf_dark_mode"] = False
    if "cf_shell_context" not in st.session_state:
        st.session_state["cf_shell_context"] = {
            "project_name": "AI Governance Framework v2.0",
            "model_name": "loan_v1.pkl",
            "risk_level": "Moderate",
            "user_role": "Admin",
            "version": "v2.0.0",
            "compliance_status": "Under Review",
        }
    if "cf_module_progress" not in st.session_state:
        st.session_state["cf_module_progress"] = {}
    return {
        "session_id": str(st.session_state["cf_session_id"]),
        "started_utc": str(st.session_state["cf_session_started_utc"]),
        "exec_counter": int(st.session_state["cf_exec_counter"]),
        "dark_mode": bool(st.session_state["cf_dark_mode"]),
        "context": dict(st.session_state["cf_shell_context"]),
        "module_progress": dict(st.session_state["cf_module_progress"]),
    }


def set_shell_context(
    *,
    project_name: str | None = None,
    model_name: str | None = None,
    risk_level: str | None = None,
    user_role: str | None = None,
    version: str | None = None,
    compliance_status: str | None = None,
) -> None:
    """Update global workspace metadata shown in nav and footer."""
    _session_state()
    context = dict(st.session_state.get("cf_shell_context", {}))
    if project_name is not None:
        context["project_name"] = project_name
    if model_name is not None:
        context["model_name"] = model_name
    if risk_level is not None:
        context["risk_level"] = _risk_label(risk_level)
    if user_role is not None:
        context["user_role"] = user_role
    if version is not None:
        context["version"] = version
    if compliance_status is not None:
        context["compliance_status"] = compliance_status
    st.session_state["cf_shell_context"] = context


def set_module_progress(module_code: str, percent: int) -> None:
    """Persist module completion percentage for sidebar progress rings."""
    _session_state()
    progress = dict(st.session_state.get("cf_module_progress", {}))
    progress[module_code] = max(0, min(int(percent), 100))
    st.session_state["cf_module_progress"] = progress


def _derived_module_progress() -> dict[str, int]:
    _session_state()
    base = {item["code"]: 0 for item in MODULE_REGISTRY}
    base["SYS-000"] = 100
    base["DOC-201"] = 100
    base["DOC-202"] = 100
    persisted = dict(st.session_state.get("cf_module_progress", {}))
    for code, value in persisted.items():
        if code in base:
            base[code] = max(base[code], max(0, min(int(value), 100)))

    if st.session_state.get("model_audit_result"):
        base["MOD-101"] = max(base["MOD-101"], 100)
    if st.session_state.get("mod102_last_completed"):
        base["MOD-102"] = max(base["MOD-102"], 100)
    elif st.session_state.get("mod102_last_started"):
        base["MOD-102"] = max(base["MOD-102"], 55)
    if st.session_state.get("mod103_graph"):
        base["MOD-103"] = max(base["MOD-103"], 66)
    if st.session_state.get("mod103_effect_estimated"):
        base["MOD-103"] = max(base["MOD-103"], 100)
    if st.session_state.get("fairness_result"):
        base["MOD-104"] = max(base["MOD-104"], 100)
    if st.session_state.get("mod105_health_checked"):
        base["MOD-105"] = max(base["MOD-105"], 100)
    return base


def stage_index_from_progress(percent: int, stage_count: int) -> int:
    """Convert percent completion into 1-indexed stage index."""
    safe_count = max(1, int(stage_count))
    safe_percent = max(0, min(int(percent), 100))
    if safe_count == 1:
        return 1
    bucket = max(0, min(safe_count - 1, int(round((safe_percent / 100.0) * (safe_count - 1)))))
    return bucket + 1


def render_workflow_blueprint(stages: Sequence[tuple[str, str]], *, active_stage: int = 1) -> None:
    """Render compact stage-based execution blueprint for professional module flow."""
    if not stages:
        return
    safe_active = max(1, min(int(active_stage), len(stages)))
    tiles: list[str] = ['<div class="cf-workflow">']
    for idx, (title, subtitle) in enumerate(stages, start=1):
        if idx < safe_active:
            klass = "cf-stage cf-stage-done"
            marker = "Done"
        elif idx == safe_active:
            klass = "cf-stage cf-stage-active"
            marker = "Current"
        else:
            klass = "cf-stage cf-stage-pending"
            marker = "Pending"
        tiles.append(
            (
                f'<div class="{klass}">'
                f'<div class="cf-stage-kicker">Stage {idx:02d} · {marker}</div>'
                f'<div class="cf-stage-title">{escape(title)}</div>'
                f'<div class="cf-stage-sub">{escape(subtitle)}</div>'
                "</div>"
            )
        )
    tiles.append("</div>")
    st.markdown("".join(tiles), unsafe_allow_html=True)


def render_quality_gates(gates: Sequence[tuple[str, bool]]) -> None:
    """Render binary quality checks as structured readiness gates."""
    if not gates:
        return
    rows: list[str] = ['<div class="cf-gates">']
    for label, passed in gates:
        flag = "PASS" if bool(passed) else "PENDING"
        icon = "✅" if bool(passed) else "⏳"
        klass = "cf-gate cf-gate-ok" if bool(passed) else "cf-gate cf-gate-pending"
        rows.append(f'<div class="{klass}">{icon} {escape(label)} · {flag}</div>')
    rows.append("</div>")
    st.markdown("".join(rows), unsafe_allow_html=True)


def get_plotly_theme() -> dict[str, Any]:
    """Return active Plotly color tokens mapped to current dark/light mode."""
    dark_mode = bool(_session_state()["dark_mode"])
    if dark_mode:
        return {
            "template": "plotly_dark",
            "paper_bgcolor": "rgba(0,0,0,0)",
            "plot_bgcolor": "rgba(31,41,55,0.70)",
            "font_color": "#E5E7EB",
            "grid_color": "#334155",
            "colorway": ["#60A5FA", "#34D399", "#FBBF24", "#F87171", "#22D3EE", "#CBD5E1"],
            "gauge_steps": ["#7F1D1D", "#B45309", "#166534"],
        }
    return {
        "template": "plotly_white",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(255,255,255,0.55)",
        "font_color": "#1E293B",
        "grid_color": "#CBD5E1",
        "colorway": ["#1D4ED8", "#0F766E", "#D97706", "#DC2626", "#0891B2", "#334155"],
        "gauge_steps": ["#FCA5A5", "#FCD34D", "#86EFAC"],
    }


def auto_ping_backend(client: Any, *, cache_key: str, ttl_seconds: float = 12.0) -> dict[str, Any]:
    """Cache backend health pings for small intervals to avoid noisy request volume."""
    _session_state()
    now_epoch = time.time()
    cache = st.session_state.get(cache_key)
    if isinstance(cache, dict):
        cached_ts = float(cache.get("timestamp_epoch", 0.0))
        if now_epoch - cached_ts < float(ttl_seconds):
            return cache

    payload = client.health()
    online = isinstance(payload, dict) and "error" not in payload
    result = {
        "online": bool(online),
        "checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "timestamp_epoch": now_epoch,
        "ttl_seconds": float(ttl_seconds),
        "payload": payload,
    }
    st.session_state[cache_key] = result
    return result


def render_connection_badge(*, base_url: str, status: dict[str, Any]) -> None:
    """Render compact online/offline indicator with backend endpoint context."""
    online = bool(status.get("online"))
    state_label = "ONLINE" if online else "OFFLINE"
    level = "ok" if online else "risk"
    render_badges([badge(f"Connection: {state_label}", level), badge(base_url, "warn")])
    checked = status.get("checked_utc", "N/A")
    st.caption(f"Auto ping status updated: {checked}")


def apply_theme() -> None:
    """Inject project-wide custom CSS theme."""
    state = _session_state()
    st.markdown(_theme_css(bool(state["dark_mode"])), unsafe_allow_html=True)


def render_sidebar(active_path: str, module_code: str, module_name: str) -> None:
    """Render contextual sidebar and module links."""
    state = _session_state()
    context = dict(state["context"])
    status_map = {"ok": "🟢", "warn": "🟡", "risk": "🔴"}
    progress_map = _derived_module_progress()
    with st.sidebar:
        st.markdown(
            f"""
            <div class="cf-sidebar-block">
              <div class="cf-sidebar-title">Workspace Context</div>
              <div class="cf-sidebar-value"><strong>Active Module:</strong> {escape(module_code)} {escape(module_name)}</div>
              <div class="cf-sidebar-value"><strong>User Role:</strong> {escape(str(context.get("user_role", "Admin")))}</div>
              <div class="cf-sidebar-value"><strong>Session:</strong> {escape(state["session_id"])}</div>
              <div class="cf-sidebar-value"><strong>Started:</strong> {escape(state["started_utc"])}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("### Audit Progress")
        for module in MODULE_REGISTRY:
            percent = int(progress_map.get(module["code"], 0))
            st.markdown(
                (
                    '<div class="cf-module-row">'
                    f'<div class="cf-progress-ring" style="--cf-progress:{percent};">{percent}%</div>'
                    f'<div class="cf-module-label">{escape(module["code"])} · {escape(module["name"])}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

        audit_modules = [m for m in MODULE_REGISTRY if str(m["code"]).startswith("MOD-")]
        system_modules = [m for m in MODULE_REGISTRY if not str(m["code"]).startswith("MOD-")]

        with st.expander("Audit Modules", expanded=True):
            for module in audit_modules:
                is_active = module["path"] == active_path
                icon = module.get("icon", "•")
                status = status_map.get(str(module.get("status", "ok")), "⚪")
                pct = int(progress_map.get(module["code"], 0))
                st.page_link(
                    module["path"],
                    label=f"{icon} {module['code']} {module['name']} {status} · {pct}%",
                    use_container_width=True,
                    disabled=is_active,
                )
        with st.expander("System & Docs", expanded=False):
            for module in system_modules:
                is_active = module["path"] == active_path
                icon = module.get("icon", "•")
                status = status_map.get(str(module.get("status", "ok")), "⚪")
                pct = int(progress_map.get(module["code"], 0))
                st.page_link(
                    module["path"],
                    label=f"{icon} {module['code']} {module['name']} {status} · {pct}%",
                    use_container_width=True,
                    disabled=is_active,
                )


def workspace_header(
    module_code: str,
    title: str,
    subtitle: str,
    *,
    classification: str = "INTERNAL COMPLIANCE WORKSPACE",
    model_name: str | None = None,
    risk_level: str | None = None,
    user_role: str | None = None,
) -> None:
    """Render top navigation + workspace header."""
    _session_state()
    if any(item is not None for item in (model_name, risk_level, user_role)):
        set_shell_context(model_name=model_name, risk_level=risk_level, user_role=user_role)
    state = _session_state()
    context = dict(state["context"])

    risk = _risk_label(str(context.get("risk_level", "Moderate")))
    risk_class = _normalize_risk(risk)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    nav_left, nav_right = st.columns([6, 1], vertical_alignment="center")
    with nav_left:
        st.markdown(
            (
                '<div class="cf-top-nav">'
                f'<span class="cf-nav-project">{escape(str(context.get("project_name", "AI Governance Framework v2.0")))}</span>'
                f'<span class="cf-pill">Model: {escape(str(context.get("model_name", "loan_v1.pkl")))}</span>'
                f'<span class="cf-pill cf-risk-{risk_class}">Risk: {escape(risk)}</span>'
                f'<span class="cf-pill">Role: {escape(str(context.get("user_role", "Admin")))}</span>'
                "</div>"
            ),
            unsafe_allow_html=True,
        )
    with nav_right:
        st.toggle("Theme", key="cf_dark_mode", help="Toggle dark/light palette for charts and UI")

    st.markdown(
        f"""
        <section class="cf-shell">
          <div class="cf-shell-label">{escape(classification)}</div>
          <div class="cf-shell-title">{escape(module_code)} | {escape(title)}</div>
          <div class="cf-shell-subtitle">{escape(subtitle)}</div>
          <div class="cf-meta-grid">
            <div class="cf-meta-item">
              <div class="cf-meta-key">Session Identifier</div>
              <div class="cf-meta-value">{escape(state["session_id"])}</div>
            </div>
            <div class="cf-meta-item">
              <div class="cf-meta-key">Session Start</div>
              <div class="cf-meta-value">{escape(state["started_utc"])}</div>
            </div>
            <div class="cf-meta-item">
              <div class="cf-meta-key">Timestamp</div>
              <div class="cf-meta-value">{escape(now_utc)}</div>
            </div>
            <div class="cf-meta-item">
              <div class="cf-meta-key">Execution Counter</div>
              <div class="cf-meta-value">{int(state["exec_counter"]):04d}</div>
            </div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def section_header(title: str, *, code: str | None = None) -> None:
    """Render formal section heading with separator."""
    code_html = f'<div class="cf-section-code">{escape(code)}</div>' if code else ""
    st.markdown(
        f"""
        <div class="cf-section-title">{escape(title)}</div>
        {code_html}
        <div class="cf-divider"></div>
        """,
        unsafe_allow_html=True,
    )


@contextmanager
def section_card(title: str, *, code: str | None = None, icon: str = "") -> Iterator[None]:
    """Context manager rendering a card heading and body container."""
    with st.container(border=True):
        icon_html = f"{escape(icon)} " if icon else ""
        code_html = f'<span class="cf-pill">{escape(code)}</span>' if code else ""
        st.markdown(
            f"""
            <div class="cf-card-head">
              <div class="cf-card-title">{icon_html}{escape(title)}</div>
              <div>{code_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        yield


def note(text: str) -> None:
    """Render a compact informational block."""
    st.markdown(f'<div class="cf-note">{escape(text)}</div>', unsafe_allow_html=True)


def badge(label: str, level: str = "ok") -> str:
    """Return compact inline status token."""
    klass = {"ok": "cf-token cf-token-ok", "warn": "cf-token cf-token-warn", "risk": "cf-token cf-token-risk"}.get(
        level, "cf-token"
    )
    return f'<span class="{klass}">{escape(label)}</span>'


def log_event(module_code: str, action: str, *, level: str = "INFO", detail: str = "") -> dict[str, str]:
    """Append an execution event to the shared session log."""
    _session_state()
    next_counter = int(st.session_state["cf_exec_counter"]) + 1
    st.session_state["cf_exec_counter"] = next_counter
    event = {
        "seq": f"{next_counter:04d}",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "module": module_code,
        "level": level.upper(),
        "action": action.strip(),
        "detail": detail.strip(),
    }
    logs = list(st.session_state.get("cf_exec_log", []))
    logs.append(event)
    st.session_state["cf_exec_log"] = logs[-400:]
    return event


def render_workspace_footer() -> None:
    """Render workspace footer with version and compliance state."""
    state = _session_state()
    context = dict(state["context"])
    compliance = str(context.get("compliance_status", "Under Review"))
    level = "moderate"
    if "compliant" in compliance.lower():
        level = "low"
    if any(token in compliance.lower() for token in {"required", "critical", "breach", "high"}):
        level = "high"

    st.markdown(
        (
            '<footer class="cf-footer">'
            f'<span>Version: {escape(str(context.get("version", "v2.0.0")))}</span>'
            f'<span class="cf-pill cf-risk-{escape(level)}">Compliance: {escape(compliance)}</span>'
            "</footer>"
        ),
        unsafe_allow_html=True,
    )


def render_execution_log(*, module_code: str | None = None, limit: int = 10, title: str = "Execution Log") -> None:
    """Render recent execution entries in a scrolling terminal-like console."""
    _session_state()
    logs = list(st.session_state.get("cf_exec_log", []))
    if module_code:
        logs = [entry for entry in logs if entry.get("module") in {module_code, "SYS-000"}]
    rows = list(logs[-limit:])
    st.markdown(f"**{escape(title)} ({len(rows)})**")
    if not rows:
        note("No execution events recorded in this session.")
    else:
        parts = ['<section class="cf-terminal">']
        for idx, row in enumerate(rows):
            level = str(row.get("level", "INFO")).upper()
            detail = str(row.get("detail", "")).strip()
            detail_suffix = f" | {detail}" if detail else ""
            line = (
                f"[{row.get('timestamp', '')}] "
                f"#{row.get('seq', '')} "
                f"{row.get('module', '')} "
                f"{level:<5} "
                f"{row.get('action', '')}{detail_suffix}"
            )
            parts.append(
                f'<div class="cf-terminal-line" style="animation-delay:{idx * 70}ms;">{escape(line)}</div>'
            )
        parts.append("</section>")
        st.markdown("".join(parts), unsafe_allow_html=True)
    render_workspace_footer()


def render_key_value_table(rows: Sequence[tuple[str, str]], *, left_header: str = "Field", right_header: str = "Value") -> None:
    """Render a compact two-column table."""
    body = "".join(f"<tr><td>{escape(str(k))}</td><td>{escape(str(v))}</td></tr>" for k, v in rows)
    st.markdown(
        f"""
        <table class="cf-kv-table">
          <thead>
            <tr><th>{escape(left_header)}</th><th>{escape(right_header)}</th></tr>
          </thead>
          <tbody>{body}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )


def render_badges(tokens: Iterable[str]) -> None:
    """Render inline status token HTML strings."""
    html = "".join(tokens)
    if html:
        st.markdown(html, unsafe_allow_html=True)


def render_status_indicators(items: Sequence[tuple[str, str]]) -> None:
    """Render concise status chips with icon labels."""
    if not items:
        return
    chips = "".join(
        f'<span class="cf-status-chip">{escape(icon)} {escape(label)}</span>'
        for icon, label in items
    )
    st.markdown(f'<div class="cf-status-row">{chips}</div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str, kicker: str = "CFAudit Framework") -> None:
    """Backward-compatible wrapper for older pages."""
    workspace_header("MOD-LEGACY", title, subtitle, classification=kicker)


def card(title: str, body: str) -> None:
    """Backward-compatible wrapper for older pages."""
    with section_card(title, icon="📌"):
        st.markdown(body)
