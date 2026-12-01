"""Arayüz için ortak yardımcılar: önbellekli veri yükleme, stil ve grafik ayarları."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvlab import data as D  # noqa: E402
from pvlab import models as M  # noqa: E402

# Model renkleri: baseline'lar nötr, ağaç modelleri belirgin
COLORS = {"Ölçülmüş": "#1c1917", "B0": "#a8a29e", "B1": "#d97706", "RF": "#0d9488", "GB": "#e11d48"}
PANEL_COLORS = ["#e11d48", "#d97706", "#0d9488", "#2563eb", "#7c3aed"]

pio.templates["lumera"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, system-ui, sans-serif", size=13, color="#44403c"),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#e7e5e4", zeroline=False, linecolor="#d6d3d1"),
    yaxis=dict(gridcolor="#e7e5e4", zeroline=False, linecolor="#d6d3d1"),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    hoverlabel=dict(font_family="Inter, system-ui, sans-serif"),
))
pio.templates.default = "plotly_white+lumera"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', system-ui, sans-serif; }
/* Streamlit'in üst çubuğu ~60px; içerik onun altından başlamalı */
.block-container, [data-testid="stMainBlockContainer"] { padding-top: 5.5rem !important; max-width: 1200px; }
h1 { font-weight: 700; letter-spacing: -0.02em; }
.step { color:#e11d48; font-weight:600; font-size:.8rem; letter-spacing:.08em; text-transform:uppercase;
        line-height:1.4; margin-bottom:-.6rem; }
.lead { color:#57534e; font-size:1.05rem; max-width: 70ch; }
.card { background:#fff; border:1px solid #e7e5e4; border-radius:14px; padding:1rem 1.2rem; height:100%; }
.card .k { color:#78716c; font-size:.8rem; }
.card .v { font-size:1.6rem; font-weight:700; color:#1c1917; }
.card .s { color:#78716c; font-size:.8rem; }
.verdict { border-radius:14px; padding:1rem 1.2rem; border:1px solid; }
.verdict.ok { background:#f0fdf4; border-color:#86efac; }
.verdict.no { background:#fff7ed; border-color:#fdba74; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #e7e5e4; border-radius:14px; padding:.8rem 1rem; }
</style>
"""


def page(title: str, step: str | None = None, lead: str | None = None):
    st.set_page_config(page_title=f"Lumera · {title}", page_icon="☀️", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if step:
        st.markdown(f'<div class="step">{step}</div>', unsafe_allow_html=True)
    st.title(title)
    if lead:
        st.markdown(f'<p class="lead">{lead}</p>', unsafe_allow_html=True)


def card(label: str, value: str, sub: str = ""):
    st.markdown(f'<div class="card"><div class="k">{label}</div><div class="v">{value}</div>'
                f'<div class="s">{sub}</div></div>', unsafe_allow_html=True)


def verdict(ok: bool, title: str, body: str):
    cls = "ok" if ok else "no"
    icon = "✅" if ok else "⚠️"
    st.markdown(f'<div class="verdict {cls}"><b>{icon} {title}</b><br>{body}</div>',
                unsafe_allow_html=True)


@st.cache_data
def load_wide() -> pd.DataFrame:
    return D.load_wide()


@st.cache_data
def load_long() -> pd.DataFrame:
    return D.add_features(D.to_long(load_wide()))


def results_ready() -> bool:
    return (D.RESULTS_DIR / "summary.json").exists()


def _mtime(name: str) -> float:
    p = D.RESULTS_DIR / name
    return p.stat().st_mtime if p.exists() else 0.0


@st.cache_data
def _read_parquet(name: str, _mtime: float) -> pd.DataFrame:
    return pd.read_parquet(D.RESULTS_DIR / name)


@st.cache_data
def _read_csv(name: str, _mtime: float) -> pd.DataFrame:
    return pd.read_csv(D.RESULTS_DIR / name)


def cv_predictions() -> pd.DataFrame:
    return _read_parquet("cv_predictions.parquet", _mtime("cv_predictions.parquet"))


def lopo_predictions() -> pd.DataFrame:
    return _read_parquet("lopo_predictions.parquet", _mtime("lopo_predictions.parquet"))


def importance() -> pd.DataFrame:
    return _read_csv("importance.csv", _mtime("importance.csv"))


def cv_params() -> pd.DataFrame:
    return _read_csv("cv_params.csv", _mtime("cv_params.csv"))


def summary() -> dict:
    return json.loads((D.RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))


def require_results():
    if not results_ready():
        st.info("Model sonuçları henüz üretilmedi. **Modeller** sayfasından deneyleri çalıştırın.")
        st.stop()


def month_label(m: int) -> str:
    return D.MONTH_NAMES_TR[int(m)]
