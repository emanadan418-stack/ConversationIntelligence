"""
Conversation Intelligence System — Streamlit UI
Light workspace · sage green + terracotta · compact professional layout
Typography: Inter (body) + JetBrains Mono (timestamps/IDs)
"""
from __future__ import annotations

import os
import pathlib
import tempfile
import threading
import time
from datetime import datetime
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()  # reads .env if present; no-op when file is absent (Streamlit Cloud, Docker)

import streamlit as st

# page config must come first
st.set_page_config(
    page_title="Conversation Intelligence",
    page_icon="🎙",
    layout="wide",
    initial_sidebar_state="expanded",
)

pathlib.Path(os.getenv("DATA_DIR", "./data")).joinpath("meetings").mkdir(parents=True, exist_ok=True)

from src.audio_ingestion import format_duration, format_file_size
from src.evaluation import transcript_stats
from src.export import to_csv_action_items, to_json, to_markdown, to_plain_text
from src.pipeline import run_pipeline
from src.schemas import MeetingJob, ProcessingStatus
from src.storage import delete_job, list_jobs, load_analysis, load_job, load_transcript, save_job

# ── CSS ──────────────────────────────────────────────────────────────────────
# Palette: sage green #5E7E6B · terracotta #A85D45 · warm off-white bg #F5F3EE
# All text on light surfaces — no dark panels.
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Streamlit chrome ───────────────────────────────────────────────────── */
#MainMenu {visibility: hidden;}
footer    {visibility: hidden;}
header    {visibility: hidden;}

/* ── Global ─────────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-size: 13.5px;
}
h1,h2,h3,h4,h5 { font-family:'Inter',sans-serif; font-weight:600; letter-spacing:-0.015em; }

/* narrow main container — fits a 1366px laptop comfortably */
.main .block-container {
    padding: 0.9rem 1.5rem 2rem;
    max-width: 1180px;
}

/* ── Sidebar — narrow light panel ─────────────────────────────────────── */
section[data-testid="stSidebar"] {
    width: 210px !important;
    min-width: 210px !important;
}
section[data-testid="stSidebar"] > div:first-child {
    width: 210px !important;
    padding-top: 0 !important;
}
[data-testid="stSidebar"] {
    background-color: #EDE9E3 !important;
    border-right: 1px solid #D4CFC7;
}
[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stMarkdown span { color: #3A3630 !important; }
[data-testid="stSidebar"] hr { border-color: #D4CFC7; margin: 0.4rem 0; }

[data-testid="stSidebar"] .stButton > button {
    background: transparent; color: #5A5450 !important; border: none;
    text-align: left; width: 100%; font-size: 0.8rem; font-weight: 500;
    padding: 0.35rem 0.7rem; border-radius: 5px; font-family: 'Inter', sans-serif;
    transition: all 0.1s;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(94,126,107,0.14) !important; color: #1C1A17 !important; border: none;
}
[data-testid="stSidebar"] .stButton > button:focus {
    outline: 2px solid #5E7E6B; outline-offset: 1px; box-shadow: none;
}

/* ── Main buttons ──────────────────────────────────────────────────────── */
.stButton > button[kind="primary"] {
    background: #5E7E6B !important; color: #FFFFFF !important; border: none !important;
    border-radius: 6px !important; font-weight: 600; font-size: 0.8rem;
    padding: 0.4rem 1rem; transition: background 0.1s;
}
.stButton > button[kind="primary"]:hover { background: #4D6B59 !important; }
.stButton > button[kind="secondary"] {
    background: #FFFFFF !important; color: #2D2A26 !important;
    border: 1px solid #D4CFC7 !important; border-radius: 6px !important;
    font-size: 0.8rem; font-weight: 500;
}
.stButton > button[kind="secondary"]:hover { background: #F5F3EE !important; border-color: #B8B2AA !important; }
.main .stButton > button { border-radius: 6px !important; font-family: 'Inter', sans-serif !important; font-size: 0.8rem !important; }

.stDownloadButton > button {
    background: #FFFFFF !important; color: #5E7E6B !important;
    border: 1px solid #B8D0BF !important; border-radius: 6px !important;
    font-weight: 500; font-size: 0.8rem; transition: all 0.1s;
}
.stDownloadButton > button:hover { background: #F0F5F2 !important; border-color: #5E7E6B !important; }

/* ── Inputs ─────────────────────────────────────────────────────────────── */
.stTextInput input, .stTextArea textarea, .stNumberInput input {
    border: 1px solid #D4CFC7 !important; border-radius: 6px !important;
    font-family: 'Inter', sans-serif !important; font-size: 0.8rem !important;
    color: #1C1A17 !important; background: #FFFFFF !important;
    transition: border-color 0.1s;
}
.stTextInput input:focus, .stTextArea textarea:focus {
    border-color: #5E7E6B !important; box-shadow: 0 0 0 2px rgba(94,126,107,0.15) !important;
}
label { font-size: 0.75rem !important; color: #5A5450 !important; font-weight: 500 !important; }

/* ── Progress / tabs / expander ─────────────────────────────────────────── */
.stProgress > div > div > div { background: #5E7E6B !important; border-radius: 999px; }
.stProgress > div > div       { background: #D4CFC7 !important; border-radius: 999px; }

.stTabs [data-baseweb="tab-list"] { background: transparent !important; border-bottom: 1.5px solid #D4CFC7; gap: 0; }
.stTabs [data-baseweb="tab"] {
    background: transparent !important; color: #7A736C !important;
    font-family: 'Inter', sans-serif !important; font-weight: 500; font-size: 0.8rem;
    padding: 0.45rem 1rem !important; border-bottom: 2px solid transparent !important;
    margin-bottom: -1.5px;
}
.stTabs [aria-selected="true"] { color: #5E7E6B !important; border-bottom-color: #5E7E6B !important; }

.streamlit-expander { border: 1px solid #D4CFC7 !important; border-radius: 7px !important; background: #FFFFFF !important; }
.streamlit-expander > details > summary {
    font-family: 'Inter', sans-serif !important; font-weight: 500; font-size: 0.8rem; color: #2D2A26 !important;
}
.stAlert { border-radius: 6px !important; font-family: 'Inter', sans-serif !important; font-size: 0.8rem !important; }

/* ── Metric overrides ────────────────────────────────────────────────────── */
[data-testid="stMetricValue"] { font-family:'Inter',sans-serif !important; color:#1C1A17 !important; font-weight:700 !important; font-size:1.3rem !important; }
[data-testid="stMetricLabel"] { font-family:'Inter',sans-serif !important; color:#7A736C !important; font-size:0.68rem !important; font-weight:500 !important; text-transform:uppercase !important; letter-spacing:0.06em !important; }

/* ════════════ CUSTOM COMPONENTS ════════════════════════════════════════════ */

/* ── App logo (sidebar) ─────────────────────────────────────────────────── */
.app-logo { padding: 0.8rem 0.7rem 0.6rem; border-bottom: 1px solid #D4CFC7; margin-bottom: 0.3rem; }
.app-logo-name { font-size: 0.82rem; font-weight: 700; color: #1C1A17; display: flex; align-items: center; gap: 6px; }
.app-logo-dot  { width: 7px; height: 7px; background: #A85D45; border-radius: 50%; flex-shrink: 0; }
.app-logo-sub  { font-size: 0.63rem; color: #857F78; margin-top: 2px; padding-left: 13px; }
.nav-section   { font-size: 0.6rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em; color: #9A9490; padding: 0.4rem 0.7rem 0.1rem; }

/* ── Page header ─────────────────────────────────────────────────────────── */
.pg-header { margin-bottom: 1rem; padding-bottom: 0.65rem; border-bottom: 1px solid #D9D4CC; display: flex; align-items: baseline; gap: 0.6rem; }
.pg-title  { font-size: 1.1rem; font-weight: 700; color: #1C1A17; letter-spacing: -0.02em; margin: 0; }
.pg-sub    { font-size: 0.75rem; color: #857F78; }

/* ── Status badge ───────────────────────────────────────────────────────── */
.badge  { display: inline-flex; align-items: center; padding: 0.15em 0.55em; border-radius: 999px; font-size: 0.65rem; font-weight: 600; letter-spacing: 0.02em; }
.badge-complete { background: #DCE9DF; color: #2E6048; }
.badge-failed   { background: #F5E8E6; color: #9B3627; }
.badge-pending  { background: #EDEBE7; color: #6A6460; }
.badge-running  { background: #E2EBE6; color: #3A6050; }

/* ── Upload zone ────────────────────────────────────────────────────────── */
.upload-wrap {
    border: 1.5px dashed #C4BEB6; border-radius: 10px; padding: 1.4rem 1.2rem;
    text-align: center; background: #FAF8F5;
}
.upload-icon  { font-size: 1.6rem; display: block; margin-bottom: 0.4rem; }
.upload-title { font-size: 0.88rem; font-weight: 600; color: #1C1A17; margin-bottom: 0.15rem; }
.upload-sub   { font-size: 0.72rem; color: #857F78; }

/* ── Meeting row (home) ─────────────────────────────────────────────────── */
.meet-row {
    display: flex; align-items: center; padding: 0.6rem 0.75rem;
    background: #FFFFFF; border: 1px solid #D9D4CC; border-radius: 7px;
    margin-bottom: 0.35rem; gap: 0.65rem; transition: box-shadow 0.1s, border-color 0.1s;
}
.meet-row:hover { box-shadow: 0 1px 6px rgba(0,0,0,.07); border-color: #B8D0BF; }
.meet-row-icon  { font-size: 1rem; flex-shrink: 0; }
.meet-row-info  { flex: 1; min-width: 0; }
.meet-row-title { font-size: 0.82rem; font-weight: 600; color: #1C1A17; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.meet-row-meta  { font-size: 0.69rem; color: #857F78; margin-top: 1px; }
.meet-row-right { flex-shrink: 0; }

/* ── Meeting banner (results) ───────────────────────────────────────────── */
.meet-banner {
    background: #FFFFFF; border: 1px solid #D9D4CC; border-radius: 8px;
    padding: 0.75rem 1rem; margin-bottom: 0.9rem; display: flex; align-items: center; gap: 0.75rem;
}
.meet-banner-icon  { font-size: 1.3rem; flex-shrink: 0; }
.meet-banner-info  { flex: 1; min-width: 0; }
.meet-banner-title { font-size: 0.9rem; font-weight: 700; color: #1C1A17; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.meet-banner-meta  { display: flex; gap: 0.5rem; flex-wrap: wrap; margin-top: 3px; }
.chip { display: inline-flex; align-items: center; gap: 2px; padding: 0.1em 0.45em; border-radius: 4px; background: #EDEBE7; color: #5A5450; font-size: 0.68rem; font-weight: 500; }

/* ── Pipeline tracker ───────────────────────────────────────────────────── */
.pl-stage    { display: flex; align-items: flex-start; gap: 0.5rem; }
.pl-timeline { display: flex; flex-direction: column; align-items: center; min-width: 20px; }
.pl-dot { width: 20px; height: 20px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.62rem; font-weight: 700; flex-shrink: 0; }
.pl-done    { background: #DCE9DF; color: #2E6048; border: 1.5px solid #5E7E6B; }
.pl-fail    { background: #F5E8E6; color: #9B3627; border: 1.5px solid #C0433A; }
.pl-active  { background: #E2EBE6; color: #3A6050; border: 1.5px solid #5E7E6B; animation: pdot 1.3s infinite; }
.pl-pending { background: #EDEBE7; color: #9A9490; border: 1.5px solid #C4BEB6; }
@keyframes pdot { 0%,100%{box-shadow:0 0 0 0 rgba(94,126,107,.4)} 50%{box-shadow:0 0 0 5px rgba(94,126,107,0)} }
.pl-line      { width: 1.5px; flex: 1; min-height: 16px; background: #D4CFC7; margin: 1px 0; }
.pl-line-done { background: rgba(94,126,107,.4); }
.pl-body      { flex: 1; padding-bottom: 0.75rem; }
.pl-name        { font-size: 0.8rem; font-weight: 600; color: #1C1A17; margin-bottom: 1px; }
.pl-name-active { color: #3A6050; }
.pl-name-done   { color: #2E6048; }
.pl-name-fail   { color: #9B3627; }
.pl-dur { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: #857F78; }
.pl-err { font-size: 0.72rem; color: #9B3627; margin-top: 3px; padding: 0.3rem 0.5rem; background: #F5E8E6; border-radius: 4px; border-left: 2.5px solid #C0433A; }

/* ── Summary panel ──────────────────────────────────────────────────────── */
.sum-panel  { background: #FFFFFF; border: 1px solid #D9D4CC; border-radius: 8px; padding: 0.85rem 1rem; }
.sum-label  { font-size: 0.6rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em; color: #9A9490; margin-bottom: 0.3rem; }
.sum-text   { font-size: 0.82rem; line-height: 1.6; color: #2D2A26; }
.topic-pill { display: inline-block; padding: 0.15em 0.55em; background: #EDEBE7; border: 1px solid #D4CFC7; border-radius: 999px; font-size: 0.68rem; font-weight: 500; color: #5A5450; margin: 2px; }
.model-tag  { display: inline-flex; align-items: center; gap: 3px; padding: 0.15em 0.5em; border-radius: 5px; font-size: 0.65rem; font-weight: 500; font-family: 'JetBrains Mono', monospace; }
.model-llm      { background: #E2EBE6; color: #2E5041; }
.model-fallback { background: #F5EDDF; color: #7A5520; }

/* ── Intelligence card ──────────────────────────────────────────────────── */
.ic {
    background: #FFFFFF; border: 1px solid #D9D4CC; border-left: 3px solid #C4BEB6;
    border-radius: 0 7px 7px 0; padding: 0.6rem 0.75rem; margin-bottom: 0.4rem;
}
.ic-decision { border-left-color: #A85D45; }
.ic-action   { border-left-color: #5E7E6B; }
.ic-question { border-left-color: #9B7A42; }
.ic-risk     { border-left-color: #C0433A; }
.ic-kind { font-size: 0.58rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 0.25rem; }
.ic-kind-decision { color: #A85D45; }
.ic-kind-action   { color: #3A6050; }
.ic-kind-question { color: #7A5520; }
.ic-kind-risk     { color: #9B3627; }
.ic-text  { font-size: 0.82rem; font-weight: 500; color: #1C1A17; line-height: 1.5; margin-bottom: 0.3rem; }
.ic-chips { display: flex; gap: 0.3rem; flex-wrap: wrap; margin-bottom: 0.3rem; }
.ch         { display: inline-flex; align-items: center; padding: 0.1em 0.45em; border-radius: 3px; font-size: 0.65rem; font-weight: 500; }
.ch-owner    { background: #E2EBE6; color: #2E5041; }
.ch-deadline { background: #F5EDDF; color: #7A5520; }
.ch-status   { background: #DCE9DF; color: #2E6048; }
.ch-raised   { background: #EDEBE7; color: #5A5450; }
.ic-note { font-size: 0.68rem; color: #9A9490; font-style: italic; margin-bottom: 0.25rem; }

/* ── Evidence block ─────────────────────────────────────────────────────── */
.ev     { padding: 0.35rem 0.6rem; background: #FAF8F5; border-left: 2.5px solid #D4CFC7; border-radius: 0 5px 5px 0; margin-top: 0.3rem; }
.ev-row { display: flex; gap: 0.4rem; align-items: baseline; margin-bottom: 1px; }
.ev-ts  { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: #5E7E6B; font-weight: 500; white-space: nowrap; }
.ev-spk { font-size: 0.68rem; font-weight: 600; color: #5A5450; }
.ev-text { font-size: 0.72rem; color: #7A736C; font-style: italic; line-height: 1.45; }

/* ── Speaker legend + bubbles ───────────────────────────────────────────── */
.spk-legend { display: flex; gap: 0.3rem; flex-wrap: wrap; padding: 0.5rem 0.75rem; background: #FFFFFF; border: 1px solid #D9D4CC; border-radius: 7px; margin-bottom: 0.65rem; }
.spk-pill   { display: inline-flex; align-items: center; gap: 4px; padding: 0.2em 0.55em; border-radius: 999px; font-size: 0.7rem; font-weight: 600; }
.spk-swatch { width: 7px; height: 7px; border-radius: 50%; flex-shrink: 0; }

.turn-wrap { display: flex; gap: 0.5rem; margin-bottom: 0.6rem; align-items: flex-start; }
.turn-av   { width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center; font-size: 0.58rem; font-weight: 700; flex-shrink: 0; margin-top: 1px; }
.turn-body { flex: 1; }
.turn-hdr  { display: flex; align-items: baseline; gap: 0.35rem; margin-bottom: 2px; }
.turn-name { font-size: 0.75rem; font-weight: 700; }
.turn-ts   { font-family: 'JetBrains Mono', monospace; font-size: 0.63rem; color: #9A9490; }
.turn-text { font-size: 0.82rem; line-height: 1.55; color: #2D2A26; padding: 0.4rem 0.65rem; border-radius: 0 7px 7px 7px; background: #FAF8F5; border: 1px solid #D9D4CC; }
.turn-text .hl { background: #F5EDDF; border-radius: 2px; padding: 0 2px; }

/* ── Stats + timing ─────────────────────────────────────────────────────── */
.stat-row  { display: grid; grid-template-columns: repeat(4,1fr); gap: 0.5rem; margin-bottom: 0.9rem; }
.stat-cell { background: #FFFFFF; border: 1px solid #D9D4CC; border-radius: 7px; padding: 0.65rem 0.75rem; text-align: center; }
.stat-val  { font-size: 1.35rem; font-weight: 700; color: #1C1A17; letter-spacing: -0.025em; line-height: 1.1; }
.stat-lbl  { font-size: 0.63rem; color: #857F78; text-transform: uppercase; letter-spacing: 0.07em; font-weight: 500; margin-top: 2px; }

.timing-row   { display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.4rem; }
.timing-lbl   { font-size: 0.72rem; font-weight: 500; color: #5A5450; width: 90px; flex-shrink: 0; }
.timing-track { flex: 1; height: 5px; background: #EDEBE7; border-radius: 3px; overflow: hidden; }
.timing-bar   { height: 100%; background: #5E7E6B; border-radius: 3px; min-width: 3px; }
.timing-bar-fail { background: #C0433A; }
.timing-dur   { font-family: 'JetBrains Mono', monospace; font-size: 0.65rem; color: #857F78; width: 40px; text-align: right; flex-shrink: 0; }

/* ── Log block (light, readable) ───────────────────────────────────────── */
.log-block { background: #F5F3EE; border: 1px solid #D4CFC7; border-radius: 6px; padding: 0.65rem 0.8rem; font-family: 'JetBrains Mono', monospace; font-size: 0.7rem; color: #3A3630; max-height: 180px; overflow-y: auto; line-height: 1.6; }

/* ── Empty state ────────────────────────────────────────────────────────── */
.empty-state  { text-align: center; padding: 1.75rem 1rem; }
.empty-icon   { font-size: 1.75rem; display: block; margin-bottom: 0.4rem; }
.empty-title  { font-size: 0.88rem; font-weight: 600; color: #3A3630; margin-bottom: 0.2rem; }
.empty-sub    { font-size: 0.75rem; color: #857F78; }

/* ── Settings section ───────────────────────────────────────────────────── */
.settings-sec { background: #FFFFFF; border: 1px solid #D9D4CC; border-radius: 8px; padding: 0.85rem 1.1rem; margin-bottom: 0.65rem; }
.settings-ttl { font-size: 0.6rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.09em; color: #9A9490; margin-bottom: 0.65rem; }

/* ── Section divider ────────────────────────────────────────────────────── */
.sec-title { font-size: 0.65rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #9A9490; margin: 0.8rem 0 0.45rem; }
</style>
""", unsafe_allow_html=True)


# ── Speaker color system ─────────────────────────────────────────────────────
_SPK_COLORS = ["#5E7E6B","#A85D45","#7A6E42","#6B5E7E","#7E5E6B","#3D6E72","#7E6B3D"]
_SPK_BG     = ["#E2EBE6","#F5E8E6","#F0ECD8","#EBE2EB","#EBE2E6","#D8ECEE","#F0EDD8"]
_SPK_TEXT   = ["#2E5041","#7A3828","#5A4E22","#4A2E5A","#5A2E42","#1E4E50","#5A4E22"]


def _spk_idx(speaker: str, speakers: list) -> int:
    try:
        return speakers.index(speaker) % len(_SPK_COLORS)
    except ValueError:
        return 0


def _spk_initials(speaker: str) -> str:
    parts = speaker.strip().split()
    if len(parts) >= 2:
        return (parts[0][0] + parts[1][0]).upper()
    return speaker[:2].upper() if speaker else "?"


# ── Core helpers ─────────────────────────────────────────────────────────────

def _init_session():
    defaults = {
        "page": "Home",
        "active_job_id": None,
        "pipeline_running": False,
        "pipeline_messages": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def go_to(page: str, job_id: Optional[str] = None):
    st.session_state.page = page
    if job_id is not None:
        st.session_state.active_job_id = job_id


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _status_badge(status: ProcessingStatus) -> str:
    cls = {
        ProcessingStatus.COMPLETE: "badge-complete",
        ProcessingStatus.FAILED:   "badge-failed",
        ProcessingStatus.PENDING:  "badge-pending",
    }.get(status, "badge-running")
    label = status.value.upper()
    return f'<span class="badge {cls}">{label}</span>'


# ── Sidebar ──────────────────────────────────────────────────────────────────

def sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="app-logo">
          <div class="app-logo-name">
            <div class="app-logo-dot"></div>Conversation Intelligence
          </div>
          <div class="app-logo-sub">Local-first meeting analysis</div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="nav-section">Navigate</div>', unsafe_allow_html=True)

        nav = [
            ("🏠", "Home"),
            ("📊", "Results"),
            ("📝", "Transcript"),
            ("📈", "Evaluation"),
            ("⚙️", "Settings"),
        ]
        for icon, page in nav:
            if st.button(f"{icon}  {page}", use_container_width=True, key=f"nav_{page}"):
                go_to(page)

        jobs = list_jobs()
        if jobs:
            st.markdown('<div class="nav-section" style="margin-top:.6rem">Meetings</div>', unsafe_allow_html=True)
            for j in jobs[:7]:
                dot = {
                    ProcessingStatus.COMPLETE: "#059669",
                    ProcessingStatus.FAILED:   "#DC2626",
                    ProcessingStatus.PENDING:  "#64748B",
                }.get(j.status, "#6B7280")
                title = (j.title or j.meeting_id[:10])[:24]
                # Render dot + title as button
                label = f"● {title}"
                if st.button(label, key=f"sl_{j.meeting_id}", use_container_width=True):
                    go_to("Results", j.meeting_id)


# ── Page: Home ───────────────────────────────────────────────────────────────

def page_home():
    st.markdown('<div class="pg-header"><span class="pg-title">Workspace</span><span class="pg-sub">Upload a recording to begin</span></div>', unsafe_allow_html=True)

    left, right = st.columns([5, 6], gap="large")

    with left:
        st.markdown('<div class="upload-wrap"><span class="upload-icon">🎙</span><div class="upload-title">Upload a recording</div><div class="upload-sub">WAV · MP3 · FLAC · OGG · M4A · AAC</div></div>', unsafe_allow_html=True)

        uploaded = st.file_uploader(
            "Audio file",
            type=["wav", "mp3", "flac", "ogg", "m4a", "aac", "webm"],
            label_visibility="collapsed",
        )

        if uploaded:
            st.markdown(f'<div style="font-size:.8rem;color:#059669;margin:-.4rem 0 .6rem;font-weight:500">✓ {uploaded.name} · {format_file_size(uploaded.size)}</div>', unsafe_allow_html=True)

            with st.expander("Processing options", expanded=False):
                n_spk = st.number_input("Speakers (0 = auto-detect)", min_value=0, max_value=6, value=0)
                whisper_sz = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=1)
                ollama_mdl = st.text_input("Ollama model", value=os.getenv("OLLAMA_MODEL", "llama3.2:3b"))

            if st.button("▶  Start Processing", type="primary", use_container_width=True):
                _start_pipeline(
                    uploaded,
                    n_speakers=int(n_spk) if n_spk > 0 else None,
                    whisper_model=whisper_sz,
                    ollama_model=ollama_mdl,
                )

    with right:
        jobs = list_jobs()
        if not jobs:
            st.markdown("""
            <div class="empty-state">
              <span class="empty-icon">📂</span>
              <div class="empty-title">No recordings yet</div>
              <div class="empty-sub">Upload an audio file on the left to get started.</div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="sec-title">Recent recordings</div>', unsafe_allow_html=True)
            for j in jobs[:10]:
                badge = _status_badge(j.status)
                title = j.title or j.meeting_id[:14]
                meta_parts = [j.created_at.strftime("%b %d, %Y")]
                if j.audio_metadata:
                    meta_parts.insert(0, format_duration(j.audio_metadata.duration_seconds))
                meta = "  ·  ".join(meta_parts)
                st.markdown(f"""
                <div class="meet-row">
                  <div class="meet-row-icon">🗂</div>
                  <div class="meet-row-info">
                    <div class="meet-row-title">{title}</div>
                    <div class="meet-row-meta">{meta}</div>
                  </div>
                  <div class="meet-row-right">{badge}</div>
                </div>""", unsafe_allow_html=True)
                # Invisible button overlay for click (placed right after the card)
                if st.button("Open →", key=f"home_open_{j.meeting_id}"):
                    go_to("Results", j.meeting_id)


# ── Pipeline runner ───────────────────────────────────────────────────────────

def _start_pipeline(uploaded_file, n_speakers, whisper_model, ollama_model):
    suffix = pathlib.Path(uploaded_file.name).suffix
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    tmp.write(uploaded_file.read())
    tmp.flush()
    tmp.close()
    tmp_path = tmp.name

    job = MeetingJob(title=pathlib.Path(uploaded_file.name).stem)
    save_job(job)

    st.session_state.active_job_id = job.meeting_id
    st.session_state.pipeline_running = True
    _messages: list = []
    st.session_state.pipeline_messages = _messages

    def run():
        def cb(stage, msg):
            _messages.append(f"[{stage}] {msg}")
        try:
            run_pipeline(job, tmp_path, status_callback=cb,
                         n_speakers=n_speakers, whisper_model=whisper_model,
                         ollama_model=ollama_model)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    threading.Thread(target=run, daemon=True).start()
    go_to("Processing")
    st.rerun()


# ── Page: Processing ─────────────────────────────────────────────────────────

_PIPELINE_STAGES = [
    ("validate",       "Validate"),
    ("preprocess",     "Preprocess"),
    ("transcribe",     "Transcribe"),
    ("diarize",        "Diarize"),
    ("align",          "Align"),
    ("analyze",        "Analyse"),
    ("validate_output","Validate Output"),
]

_STATUS_TO_STAGE = {
    ProcessingStatus.VALIDATING:        "validate",
    ProcessingStatus.PREPROCESSING:     "preprocess",
    ProcessingStatus.TRANSCRIBING:      "transcribe",
    ProcessingStatus.DIARIZING:         "diarize",
    ProcessingStatus.ALIGNING:          "align",
    ProcessingStatus.ANALYZING:         "analyze",
    ProcessingStatus.VALIDATING_OUTPUT: "validate_output",
}


def _stage_state(stage_key: str, job: MeetingJob) -> tuple:
    """Return (state, duration_str, error) where state ∈ done|fail|active|pending."""
    result = next((r for r in job.stage_results if r.stage == stage_key), None)
    if result:
        dur = f"{result.duration_seconds:.1f}s" if result.duration_seconds else ""
        if result.status == "success":
            return "done", dur, None
        return "fail", dur, result.error
    # Is this the currently-running stage?
    if job.status not in (ProcessingStatus.COMPLETE, ProcessingStatus.FAILED):
        current = _STATUS_TO_STAGE.get(job.status)
        if current == stage_key:
            return "active", "running…", None
    return "pending", "", None


def page_processing():
    job_id = st.session_state.active_job_id
    if not job_id:
        st.warning("No active job.")
        return

    job = load_job(job_id)
    if job is None:
        st.error("Job not found.")
        return

    title = job.title or job_id[:14]
    badge = _status_badge(job.status)
    st.markdown(f'<div class="pg-header"><span class="pg-title">{title}</span>{badge}</div>',
                unsafe_allow_html=True)

    # Progress bar
    stage_order = list(_STATUS_TO_STAGE.keys()) + [ProcessingStatus.COMPLETE]
    try:
        prog = (stage_order.index(job.status) + 1) / len(stage_order)
    except ValueError:
        prog = 0.0
    st.progress(min(prog, 1.0))

    left, right = st.columns([4, 5], gap="large")

    with left:
        st.markdown('<div class="sec-title">Pipeline</div>', unsafe_allow_html=True)
        # Build pipeline HTML
        html_parts = []
        for i, (key, label) in enumerate(_PIPELINE_STAGES):
            state, dur, err = _stage_state(key, job)
            dot_cls = {"done":"pl-done","fail":"pl-fail","active":"pl-active","pending":"pl-pending"}[state]
            dot_sym = {"done":"✓","fail":"✕","active":"●","pending":str(i+1)}[state]
            name_cls = {"done":"pl-name-done","fail":"pl-name-fail","active":"pl-name-active","pending":""}[state]
            is_last = i == len(_PIPELINE_STAGES) - 1
            line_cls = "pl-line-done" if state == "done" else ""

            err_html = f'<div class="pl-err">{err}</div>' if err else ""
            dur_html = f'<div class="pl-dur">{dur}</div>' if dur else ""
            line_html = "" if is_last else f'<div class="pl-line {line_cls}"></div>'

            html_parts.append(f"""
            <div class="pl-stage">
              <div class="pl-timeline">
                <div class="pl-dot {dot_cls}">{dot_sym}</div>
                {line_html}
              </div>
              <div class="pl-body">
                <div class="pl-name {name_cls}">{label}</div>
                {dur_html}{err_html}
              </div>
            </div>""")

        st.markdown("".join(html_parts), unsafe_allow_html=True)

    with right:
        if job.warnings:
            for w in job.warnings:
                st.warning(w)

        messages = st.session_state.get("pipeline_messages", [])
        if messages:
            st.markdown('<div class="sec-title">Activity log</div>', unsafe_allow_html=True)
            lines = "".join(f"<div>{m}</div>" for m in messages[-15:])
            st.markdown(f'<div class="log-block">{lines}</div>', unsafe_allow_html=True)

        if job.status == ProcessingStatus.COMPLETE:
            st.success("Processing complete.")
            if st.button("View results →", type="primary"):
                go_to("Results", job_id)
        elif job.status == ProcessingStatus.FAILED:
            st.error(f"Failed: {job.error_message}")
            if st.button("↩ Back"):
                go_to("Home")
        else:
            time.sleep(2)
            st.rerun()


# ── Evidence renderer ─────────────────────────────────────────────────────────

def _render_evidence(evidence) -> str:
    if not evidence:
        return '<div style="font-size:.75rem;color:#94A3B8;margin-top:.35rem">No transcript evidence linked.</div>'
    rows = []
    for ev in evidence:
        ts = _fmt_time(ev.start)
        spk_html = f'<span class="ev-spk">{ev.speaker}</span> ' if ev.speaker else ""
        rows.append(f"""
        <div class="ev-row">
          <span class="ev-ts">[{ts}]</span>
          {spk_html}
          <span class="ev-text">"{ev.text}"</span>
        </div>""")
    return f'<div class="ev">{"".join(rows)}</div>'


# ── Page: Results ────────────────────────────────────────────────────────────

def page_results():
    job_id = st.session_state.active_job_id
    if not job_id:
        jobs = list_jobs()
        completed = [j for j in jobs if j.status == ProcessingStatus.COMPLETE]
        if not completed:
            st.markdown("""<div class="empty-state"><span class="empty-icon">📊</span>
            <div class="empty-title">No completed analyses yet</div>
            <div class="empty-sub">Upload and process a recording on the Home page.</div></div>""",
            unsafe_allow_html=True)
            return
        job_id = completed[0].meeting_id
        st.session_state.active_job_id = job_id

    job = load_job(job_id)
    if not job:
        st.error("Meeting not found.")
        return

    transcript = load_transcript(job.transcript_path) if job.transcript_path else None
    analysis   = load_analysis(job.analysis_path)   if job.analysis_path   else None

    # ── Banner ─────────────────────────────────────────────────────────────
    badge = _status_badge(job.status)
    dur_chip = ""
    size_chip = ""
    if job.audio_metadata:
        m = job.audio_metadata
        dur_chip  = f'<span class="chip">⏱ {format_duration(m.duration_seconds)}</span>'
        size_chip = f'<span class="chip">💾 {format_file_size(m.file_size_bytes)}</span>'
    date_chip = f'<span class="chip">📅 {job.created_at.strftime("%b %d, %Y %H:%M")}</span>'

    new_title = st.text_input("title", value=job.title or "", label_visibility="collapsed",
                              placeholder="Meeting title…", key="results_title_input")
    if new_title != job.title:
        job.title = new_title
        save_job(job)

    display_title = job.title or job.meeting_id[:16]
    st.markdown(f"""
    <div class="meet-banner">
      <div class="meet-banner-icon">🎙</div>
      <div class="meet-banner-info">
        <div class="meet-banner-title">{display_title}</div>
        <div class="meet-banner-meta">{badge}{dur_chip}{size_chip}{date_chip}</div>
      </div>
    </div>""", unsafe_allow_html=True)

    # Warnings
    for w in job.warnings:
        st.warning(w)
    if analysis:
        for w in analysis.warnings:
            st.warning(w)

    if not analysis:
        st.info("Analysis not yet available for this recording.")
        if st.button("▶  Run Analysis") and job.transcript_path:
            go_to("Processing", job_id)
        return

    # ── Two-panel layout ───────────────────────────────────────────────────
    left, right = st.columns([3, 7], gap="large")

    with left:
        is_fallback = analysis.llm_model == "rule-based-fallback"
        model_cls = "model-fallback" if is_fallback else "model-llm"
        model_label = "Pattern matching" if is_fallback else analysis.llm_model

        st.markdown(f"""
        <div class="sum-panel">
          <div class="sum-label">Executive Summary</div>
          <div class="sum-text">{analysis.executive_summary}</div>
        """, unsafe_allow_html=True)

        if analysis.main_topics:
            topics_html = "".join(f'<span class="topic-pill">{t}</span>' for t in analysis.main_topics)
            st.markdown(f"""
            <div style="margin-top:1rem">
              <div class="sum-label">Topics</div>
              <div>{topics_html}</div>
            </div>""", unsafe_allow_html=True)

        # Counts
        st.markdown(f"""
        <div style="margin-top:1rem;display:flex;flex-direction:column;gap:4px">
          <div class="sum-label">Findings</div>
          <div style="font-size:.8rem;color:#334155">
            {len(analysis.decisions)} decision{'s' if len(analysis.decisions)!=1 else ''} ·
            {len(analysis.action_items)} action item{'s' if len(analysis.action_items)!=1 else ''} ·
            {len(analysis.open_questions)} question{'s' if len(analysis.open_questions)!=1 else ''} ·
            {len(analysis.risks)} risk{'s' if len(analysis.risks)!=1 else ''}
          </div>
        </div>
        <div style="margin-top:1rem">
          <div class="sum-label">Analysis model</div>
          <span class="model-tag {model_cls}">{model_label}</span>
        </div>
        </div>""", unsafe_allow_html=True)

    with right:
        tabs = st.tabs(["Decisions", "Action Items", "Questions", "Risks", "Export"])

        # ── Decisions ────────────────────────────────────────────────────
        with tabs[0]:
            if not analysis.decisions:
                st.markdown('<div class="empty-state"><span class="empty-icon">✅</span><div class="empty-title">No explicit decisions identified</div><div class="empty-sub">The model found no clearly agreed-upon decisions in this recording.</div></div>', unsafe_allow_html=True)
            for d in analysis.decisions:
                note_html = f'<div class="ic-note">Note: {d.confidence_note}</div>' if d.confidence_note else ""
                ev_html = _render_evidence(d.evidence)
                st.markdown(f"""
                <div class="ic ic-decision">
                  <div class="ic-kind ic-kind-decision">Decision</div>
                  <div class="ic-text">{d.description}</div>
                  {note_html}{ev_html}
                </div>""", unsafe_allow_html=True)

        # ── Action items ──────────────────────────────────────────────────
        with tabs[1]:
            if not analysis.action_items:
                st.markdown('<div class="empty-state"><span class="empty-icon">📋</span><div class="empty-title">No action items identified</div></div>', unsafe_allow_html=True)
            for a in analysis.action_items:
                note_html = f'<div class="ic-note">Note: {a.confidence_note}</div>' if a.confidence_note else ""
                ev_html = _render_evidence(a.evidence)
                st.markdown(f"""
                <div class="ic ic-action">
                  <div class="ic-kind ic-kind-action">Action Item</div>
                  <div class="ic-text">{a.description}</div>
                  <div class="ic-chips">
                    <span class="ch ch-owner">👤 {a.owner}</span>
                    <span class="ch ch-deadline">📅 {a.deadline}</span>
                    <span class="ch ch-status">{a.status}</span>
                  </div>
                  {note_html}{ev_html}
                </div>""", unsafe_allow_html=True)

        # ── Questions ─────────────────────────────────────────────────────
        with tabs[2]:
            if not analysis.open_questions:
                st.markdown('<div class="empty-state"><span class="empty-icon">❓</span><div class="empty-title">No open questions identified</div></div>', unsafe_allow_html=True)
            for q in analysis.open_questions:
                raised_html = f'<span class="ch ch-raised">raised by {q.raised_by}</span>' if q.raised_by else ""
                ev_html = _render_evidence(q.evidence)
                st.markdown(f"""
                <div class="ic ic-question">
                  <div class="ic-kind ic-kind-question">Open Question</div>
                  <div class="ic-text">{q.text}</div>
                  <div class="ic-chips">{raised_html}</div>
                  {ev_html}
                </div>""", unsafe_allow_html=True)

        # ── Risks ────────────────────────────────────────────────────────
        with tabs[3]:
            if not analysis.risks:
                st.markdown('<div class="empty-state"><span class="empty-icon">⚠️</span><div class="empty-title">No risks identified</div></div>', unsafe_allow_html=True)
            for r in analysis.risks:
                raised_html = f'<span class="ch ch-raised">{r.raised_by}</span>' if r.raised_by else ""
                ev_html = _render_evidence(r.evidence)
                st.markdown(f"""
                <div class="ic ic-risk">
                  <div class="ic-kind ic-kind-risk">Risk</div>
                  <div class="ic-text">{r.description}</div>
                  <div class="ic-chips">{raised_html}</div>
                  {ev_html}
                </div>""", unsafe_allow_html=True)

        # ── Export ───────────────────────────────────────────────────────
        with tabs[4]:
            _export_panel(job, transcript, analysis)

    # Delete
    st.markdown("---")
    with st.expander("⚠️ Danger zone"):
        if st.button("Delete this meeting and all its data", type="secondary"):
            delete_job(job_id)
            st.session_state.active_job_id = None
            go_to("Home")
            st.rerun()


def _export_panel(job, transcript, analysis):
    md  = to_markdown(job, transcript, analysis)
    js  = to_json(job, transcript, analysis)
    txt = to_plain_text(transcript, job) if transcript else ""
    csv = to_csv_action_items(analysis)   if analysis  else ""

    fname = job.title or job.meeting_id

    exports = [
        ("📄", "Markdown Report",    "Full report with summary, decisions, action items and transcript",
         md,  f"{fname}.md",   "text/markdown"),
        ("📦", "JSON Export",        "Machine-readable complete analysis and transcript data",
         js,  f"{fname}.json", "application/json"),
        ("📃", "Transcript Text",    "Plain-text speaker-labelled transcript",
         txt, f"{fname}_transcript.txt", "text/plain"),
        ("📊", "Action Items CSV",   "Tabular list of all action items with owners and deadlines",
         csv, f"{fname}_actions.csv",    "text/csv"),
    ]

    cols = st.columns(4, gap="small")
    for col, (icon, name, desc, data, filename, mime) in zip(cols, exports):
        with col:
            st.markdown(f"""
            <div style="text-align:center;padding:.75rem .5rem .4rem;background:#F5F3EE;border:1px solid #D4CFC7;border-radius:10px;margin-bottom:.5rem">
              <div style="font-size:1.5rem;margin-bottom:.3rem">{icon}</div>
              <div style="font-size:.82rem;font-weight:600;color:#3A3630">{name}</div>
              <div style="font-size:.7rem;color:#6B6560;margin-top:2px;line-height:1.4">{desc}</div>
            </div>""", unsafe_allow_html=True)
            if data:
                st.download_button(
                    f"Download",
                    data=data,
                    file_name=filename,
                    mime=mime,
                    use_container_width=True,
                    key=f"dl_{filename}",
                )
            else:
                st.markdown('<div style="font-size:.75rem;color:#9B9690;text-align:center;padding:.3rem">Not available</div>', unsafe_allow_html=True)


# ── Page: Transcript ─────────────────────────────────────────────────────────

def page_transcript():
    job_id = st.session_state.active_job_id
    if not job_id:
        jobs = list_jobs()
        completed = [j for j in jobs if j.transcript_path]
        if not completed:
            st.markdown('<div class="empty-state"><span class="empty-icon">📝</span><div class="empty-title">No transcripts available</div><div class="empty-sub">Process a recording first.</div></div>', unsafe_allow_html=True)
            return
        job_id = completed[0].meeting_id
        st.session_state.active_job_id = job_id

    job = load_job(job_id)
    if not job or not job.transcript_path:
        st.error("Transcript not found.")
        return

    transcript = load_transcript(job.transcript_path)
    if not transcript:
        st.error("Could not load transcript file.")
        return

    title = job.title or job_id[:16]
    st.markdown(f'<div class="pg-header"><span class="pg-title">Transcript</span><span class="pg-sub">{title}</span></div>', unsafe_allow_html=True)

    if transcript.diarization_failed:
        st.warning(f"Diarization failed: {transcript.diarization_warning}. Speaker labels are absent.")

    # Controls
    ctrl_left, ctrl_right = st.columns([3, 2], gap="medium")
    with ctrl_left:
        search = st.text_input("Search transcript", placeholder="Search…", label_visibility="collapsed")
    with ctrl_right:
        all_speakers = transcript.speakers or []
        if len(all_speakers) > 1:
            filter_speakers = st.multiselect(
                "Filter speakers", options=all_speakers, default=all_speakers,
                label_visibility="collapsed"
            )
        else:
            filter_speakers = all_speakers

    # Speaker legend
    if transcript.speakers:
        pills = []
        for spk in transcript.speakers:
            idx = _spk_idx(spk, transcript.speakers)
            fg = _SPK_TEXT[idx]
            bg = _SPK_BG[idx]
            dot_color = _SPK_COLORS[idx]
            pills.append(f'<span class="spk-pill" style="background:{bg};color:{fg};border-color:{dot_color}"><span class="spk-swatch" style="background:{dot_color}"></span>{spk}</span>')
        st.markdown(f'<div class="spk-legend">{"".join(pills)}</div>', unsafe_allow_html=True)

    # Stats strip
    n_segs = len(transcript.segments)
    n_turns = len(transcript.speaker_turns) if transcript.speaker_turns else n_segs
    st.markdown(f'<div style="font-size:.75rem;color:#94A3B8;margin-bottom:.9rem">{n_turns} turns · {n_segs} segments · model: {transcript.stt_model}</div>', unsafe_allow_html=True)

    # Speaker rename
    with st.expander("✏️  Rename speakers"):
        renames = {}
        for spk in sorted(transcript.speakers):
            new_name = st.text_input(f"'{spk}' →", key=f"rename_{spk}", placeholder=spk)
            if new_name and new_name.strip() and new_name.strip() != spk:
                renames[spk] = new_name.strip()
        if renames and st.button("Apply renames"):
            from src.alignment import apply_speaker_renames
            from src.storage import save_transcript as _save_transcript
            updated = apply_speaker_renames(transcript, renames)
            job.speaker_names.update(renames)
            save_job(job)
            _save_transcript(job.meeting_id, updated)
            st.success("Speaker names updated.")
            st.rerun()

    st.markdown("---")

    # Build turn list (fall back to segments if no speaker_turns)
    turns = transcript.speaker_turns if transcript.speaker_turns else [
        type("T", (), {"speaker": s.speaker or "Unknown", "start": s.start, "end": s.end, "text": s.text})()
        for s in transcript.segments
    ]

    shown = 0
    for turn in turns:
        spk = turn.speaker or "Unknown"
        if filter_speakers and spk not in filter_speakers:
            continue
        text = turn.text
        if search and search.lower() not in text.lower():
            continue
        if search:
            # highlight (safe — search term is user input, not raw HTML)
            safe_search = search.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            text = text.replace(search, f'<span class="hl">{safe_search}</span>')

        idx = _spk_idx(spk, transcript.speakers)
        fg       = _SPK_TEXT[idx]
        bg       = _SPK_BG[idx]
        initials = _spk_initials(spk)
        ts       = _fmt_time(turn.start)

        st.markdown(f"""
        <div class="turn-wrap">
          <div class="turn-av" style="background:{bg};color:{fg}">{initials}</div>
          <div class="turn-body">
            <div class="turn-hdr">
              <span class="turn-name" style="color:{_SPK_COLORS[idx]}">{spk}</span>
              <span class="turn-ts">[{ts}]</span>
            </div>
            <div class="turn-text">{text}</div>
          </div>
        </div>""", unsafe_allow_html=True)
        shown += 1

    if search and shown == 0:
        st.info(f'No results for "{search}".')


# ── Page: Evaluation ─────────────────────────────────────────────────────────

def page_evaluation():
    st.markdown('<div class="pg-header"><span class="pg-title">Evaluation</span><span class="pg-sub">Transcript statistics and optional WER</span></div>', unsafe_allow_html=True)

    st.info("Formal WER and DER evaluation requires a human-annotated reference transcript. No WER/DER claim is made without a documented reference evaluation.")

    jobs = list_jobs()
    completed = [j for j in jobs if j.status == ProcessingStatus.COMPLETE]
    if not completed:
        st.markdown('<div class="empty-state"><span class="empty-icon">📈</span><div class="empty-title">No completed jobs to evaluate</div></div>', unsafe_allow_html=True)
        return

    titles = {j.meeting_id: (j.title or j.meeting_id[:14]) for j in completed}
    sel_id = st.selectbox("Select meeting", list(titles.keys()), format_func=lambda k: titles[k])
    job = load_job(sel_id)
    if not job or not job.transcript_path:
        return

    transcript = load_transcript(job.transcript_path)
    if not transcript:
        st.error("Transcript unavailable.")
        return

    stats = transcript_stats(transcript)

    # Stat grid
    st.markdown(f"""
    <div class="stat-row">
      <div class="stat-cell"><div class="stat-val">{stats['segment_count']}</div><div class="stat-lbl">Segments</div></div>
      <div class="stat-cell"><div class="stat-val">{stats['total_words']}</div><div class="stat-lbl">Words</div></div>
      <div class="stat-cell"><div class="stat-val">{len(stats['speakers'])}</div><div class="stat-lbl">Speakers</div></div>
      <div class="stat-cell"><div class="stat-val">{stats['uncertain_segments']}</div><div class="stat-lbl">Uncertain Segs</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown(f'<div style="font-size:.8rem;color:#6B6560;margin-bottom:1rem">STT model: <code>{stats["stt_model"]}</code> · Diarization: <code>{stats["diarization_model"]}</code></div>', unsafe_allow_html=True)

    if stats["diarization_failed"]:
        st.warning("Diarization was not successful for this recording.")

    # Stage timing
    if job.stage_results:
        max_dur = max((r.duration_seconds or 0) for r in job.stage_results) or 1
        st.markdown('<div class="sec-title">Processing time per stage</div>', unsafe_allow_html=True)
        timing_rows = []
        for r in job.stage_results:
            dur = r.duration_seconds or 0
            pct = int(dur / max_dur * 100)
            bar_cls = "timing-bar-fail" if r.status != "success" else "timing-bar"
            timing_rows.append(f"""
            <div class="timing-row">
              <div class="timing-lbl">{r.stage}</div>
              <div class="timing-track"><div class="{bar_cls}" style="width:{pct}%"></div></div>
              <div class="timing-dur">{dur:.1f}s</div>
            </div>""")
        st.markdown("".join(timing_rows), unsafe_allow_html=True)

    # WER section
    st.markdown('<div class="sec-title" style="margin-top:1.5rem">WER Evaluation (optional)</div>', unsafe_allow_html=True)
    st.markdown('<div style="font-size:.82rem;color:#6B6560;margin-bottom:.5rem">Paste a human-verified reference transcript to compute Word Error Rate. Without a reference, WER is not reported.</div>', unsafe_allow_html=True)
    reference = st.text_area("Reference transcript", height=130, label_visibility="collapsed", placeholder="Paste reference transcript here…")
    if reference and st.button("Compute WER"):
        from src.evaluation import compute_wer
        hyp = " ".join(s.text for s in transcript.segments)
        wer_val = compute_wer(reference, hyp)
        st.metric("Word Error Rate", f"{wer_val:.1%}")
        st.caption("WER is sensitive to reference formatting and punctuation normalization.")

    # AMI guidance
    with st.expander("AMI Meeting Corpus — formal evaluation guidance"):
        st.markdown("""
**Dataset:** AMI Meeting Corpus — approximately 100 hours of annotated meeting recordings.
**Access:** Free for research use; check licensing before use.
**Recommended subset:** Headset microphone (IHM) for cleaner audio.

**To evaluate on AMI data:**
1. Download a recording and its reference transcript from the AMI corpus.
2. Process the audio through this pipeline.
3. Paste the reference transcript above to compute WER.
4. For DER, compare speaker-turn annotations manually.

Do not auto-download the full corpus during setup — start with a documented sample.
""")


# ── Page: Settings ───────────────────────────────────────────────────────────

def page_settings():
    st.markdown('<div class="pg-header"><span class="pg-title">Settings</span><span class="pg-sub">Models, limits and storage</span></div>', unsafe_allow_html=True)

    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="settings-sec"><div class="settings-ttl">Models</div>', unsafe_allow_html=True)
        new_whisper = st.selectbox(
            "Whisper model (STT)",
            ["tiny", "base", "small", "medium"],
            index=["tiny","base","small","medium"].index(os.getenv("WHISPER_MODEL","base")),
            help="Models are downloaded on first use from Hugging Face. tiny≈75 MB · base≈145 MB · small≈460 MB · medium≈1.5 GB. CPU-only; 'base' recommended for most machines.",
        )
        _whisper_sizes = {"tiny": "~75 MB", "base": "~145 MB", "small": "~460 MB", "medium": "~1.5 GB"}
        st.caption(f"**{new_whisper}** — size: {_whisper_sizes.get(new_whisper,'?')} · downloaded on first use to `~/.cache/huggingface/`")
        new_ollama = st.text_input(
            "Ollama model (analysis)",
            value=os.getenv("OLLAMA_MODEL","llama3.2:3b"),
            help="Must be a model installed in your local Ollama instance.",
        )
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="settings-sec"><div class="settings-ttl">Processing limits</div>', unsafe_allow_html=True)
        max_mb  = st.number_input("Max file size (MB)",   min_value=10,  max_value=2000, value=500)
        max_hrs = st.number_input("Max duration (hours)", min_value=0.1, max_value=10.0, value=2.0, step=0.5)
        data_dir = st.text_input("Data directory", value=os.getenv("DATA_DIR", "./data"))
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="settings-sec"><div class="settings-ttl">Ollama connection</div>', unsafe_allow_html=True)
        if st.button("Test Ollama"):
            try:
                import ollama
                models = ollama.list()
                names = [m["model"] for m in models.get("models", [])]
                if names:
                    st.success(f"Connected. Models: {', '.join(names[:6])}")
                else:
                    st.warning("Connected but no models found — run `ollama pull llama3.2:3b`.")
            except Exception as e:
                st.error(f"Cannot reach Ollama: {e}")
                st.markdown("`ollama serve`  — then `ollama pull llama3.2:3b`")
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="settings-sec"><div class="settings-ttl">Privacy</div>', unsafe_allow_html=True)
        st.markdown("""<div style="font-size:.82rem;color:#334155;line-height:1.65">
All audio and transcripts are stored locally in the Data directory.<br>
No data is sent to external services unless you configure an external Ollama endpoint.<br>
Use <strong>Delete</strong> on the Results page to remove a meeting and all its data.
</div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")
    if st.button("Save settings to .env", type="primary"):
        env_path = pathlib.Path(".env")
        lines = [
            f"WHISPER_MODEL={new_whisper}",
            f"OLLAMA_MODEL={new_ollama}",
            f"MAX_FILE_SIZE_MB={max_mb}",
            f"MAX_DURATION_SECONDS={int(max_hrs * 3600)}",
            f"DATA_DIR={data_dir}",
            f"OLLAMA_HOST={os.getenv('OLLAMA_HOST', 'http://localhost:11434')}",
        ]
        try:
            env_path.write_text("\n".join(lines), encoding="utf-8")
            st.success(".env updated. Restart the app to apply the new settings.")
        except OSError as _e:
            st.warning(f"Could not write .env ({_e}). Set environment variables directly on your deployment platform instead.")


# ── Router ───────────────────────────────────────────────────────────────────

def main():
    _init_session()
    sidebar()

    page = st.session_state.page

    if page == "Home":
        page_home()
    elif page == "Processing":
        page_processing()
    elif page == "Results":
        page_results()
    elif page == "Transcript":
        page_transcript()
    elif page == "Evaluation":
        page_evaluation()
    elif page == "Settings":
        page_settings()
    else:
        page_home()


if __name__ == "__main__":
    main()
