# CardioCheck web interface: streamlit run app.py
import base64
import html
import io
import json
import time
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from matplotlib.patches import Rectangle, Wedge
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_validate
from model import build_models, cross_val, load_data, metrics, split

st.set_page_config(
    page_title="CardioCheck · Heart Overview",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASIC_COLS = "age sex cp trestbps chol fbs restecg".split()

SEX_MAP = {1: "Male", 0: "Female"}
CP_MAP = {
    1: "Typical angina",
    2: "Atypical angina",
    3: "Non-anginal pain",
    4: "Asymptomatic",
}
YN_MAP = {0: "No", 1: "Yes"}
RESTECG_MAP = {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"}
SLOPE_MAP = {1: "Upsloping", 2: "Flat", 3: "Downsloping"}
THAL_MAP = {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}
SHORT_MODEL = {"Logistic Regression": "LogReg", "Decision Tree": "Tree", "Random Forest": "RF"}

FEATURE_INFO = {
    "age": ("Age", lambda v: f"{int(v)} yrs"),
    "sex": ("Sex", lambda v: SEX_MAP.get(int(v), str(v))),
    "cp": ("Chest pain", lambda v: CP_MAP.get(int(v), str(v))),
    "trestbps": ("Resting BP", lambda v: f"{int(v)} mm Hg"),
    "chol": ("Cholesterol", lambda v: f"{int(v)} mg/dl"),
    "fbs": ("Fasting sugar > 120", lambda v: YN_MAP.get(int(v), str(v))),
    "restecg": ("Resting ECG", lambda v: RESTECG_MAP.get(int(v), str(v))),
    "thalach": ("Max heart rate", lambda v: f"{int(v)} bpm"),
    "exang": ("Exercise angina", lambda v: YN_MAP.get(int(v), str(v))),
    "oldpeak": ("ST depression", lambda v: f"{float(v):.1f}"),
    "slope": ("ST slope", lambda v: SLOPE_MAP.get(int(v), str(v))),
    "ca": ("Major vessels (ca)", lambda v: f"{int(v)}"),
    "thal": ("Thalassemia scan", lambda v: THAL_MAP.get(int(v), str(v))),
}

DEFAULT_PATIENT = {
    "age": 54, "sex": 1, "cp": 3, "trestbps": 130, "chol": 240,
    "fbs": 0, "restecg": 0, "thalach": 150, "exang": 0,
    "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 3,
}

LOW_EXAMPLE = {
    "age": 43, "sex": 0, "cp": 2, "trestbps": 118, "chol": 195,
    "fbs": 0, "restecg": 0, "thalach": 172, "exang": 0,
    "oldpeak": 0.2, "slope": 1, "ca": 0, "thal": 3,
}

HIGH_EXAMPLE = {
    "age": 63, "sex": 1, "cp": 4, "trestbps": 152, "chol": 268,
    "fbs": 0, "restecg": 2, "thalach": 122, "exang": 1,
    "oldpeak": 2.4, "slope": 2, "ca": 2, "thal": 7,
}

PAGE_TITLES = {
    "Dashboard": "Heart Overview",
    "New Screening": "New Screening",
    "History": "Patient History",
    "Models": "Model Insights",
    "Report": "Screening Report",
}

# ---------------------------------------------------------------------------
# Reference-inspired Plus Jakarta Sans minimal CSS (sharp 0px corners, full width)
# ---------------------------------------------------------------------------
st.markdown(
"""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
  --bg: #f5f5f7;
  --surface: #ffffff;
  --ink: #111827;
  --muted: #6b7280;
  --line: #dce0e7;
  --track: #edeef2;
  --red: #dc2626;
  --red-soft: #fef2f2;
  --green: #10b981;
  --green-soft: #ecfdf5;
  --amber: #f59e0b;
  --amber-soft: #fffbeb;
  --indigo: #5b6ef5;
}

*, *::before, *::after {
  border-radius: 0px !important;
  font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
  background-color: var(--bg) !important;
  color: var(--ink) !important;
}

header[data-testid="stHeader"] {
  background-color: #f5f5f7 !important;
  height: 2.8rem !important;
  border-bottom: none !important;
}
header[data-testid="stHeader"] svg,
header[data-testid="stHeader"] button,
header[data-testid="stHeader"] span {
  color: #6b7280 !important;
  fill: #6b7280 !important;
}

section[data-testid="stSidebar"],
button[data-testid="stSidebarCollapsedControl"],
div[data-testid="StyledFullScreenButton"],
button[title="View fullscreen"],
div[data-testid="stElementToolbar"] {
  display: none !important;
}

.block-container {
  max-width: 100% !important;
  width: 100% !important;
  padding: 4.1rem 1.7rem 0.65rem 1.7rem !important;
}

/* Compact vertical rhythm so entire form fits on one laptop screen */
div[data-testid="stVerticalBlock"] {
  gap: 0.48rem !important;
}
div[data-testid="stWidgetLabel"] {
  margin-bottom: 0.14rem !important;
  min-height: 0 !important;
}
div[data-testid="stWidgetLabel"] p {
  font-size: 0.8rem !important;
  font-weight: 600 !important;
  color: #374151 !important;
  line-height: 1.2 !important;
}
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-baseweb="select"] > div {
  min-height: 35px !important;
}

/* Crisp dark text on all Streamlit widgets */
label,
div[data-testid="stWidgetLabel"] p,
div[data-testid="stWidgetLabel"] span,
div[data-testid="stSlider"] *,
.stApp p {
  color: var(--ink) !important;
}
div[data-testid="stWidgetLabel"] p {
  font-size: 0.84rem !important;
  font-weight: 600 !important;
  color: #374151 !important;
}
div[data-testid="stCaptionContainer"] p {
  color: var(--muted) !important;
  font-size: 0.8rem !important;
}

/* Inputs & dropdowns */
div[data-baseweb="input"],
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"],
div[data-baseweb="select"] > div {
  background-color: #ffffff !important;
  border-color: #dde1e7 !important;
  color: var(--ink) !important;
}
div[data-baseweb="input"] input,
div[data-baseweb="select"] input,
div[data-baseweb="select"] span,
div[data-baseweb="select"] div {
  color: var(--ink) !important;
  -webkit-text-fill-color: var(--ink) !important;
  font-size: 0.9rem !important;
}
div[data-testid="stNumberInput"] button,
div[data-baseweb="input"] svg,
div[data-baseweb="select"] svg {
  background-color: #f9fafb !important;
  color: #374151 !important;
  fill: #374151 !important;
}
ul[role="listbox"], ul[role="listbox"] li, div[data-baseweb="popover"] > div {
  background-color: #ffffff !important;
  color: var(--ink) !important;
  border-color: #dde1e7 !important;
}
ul[role="listbox"] li:hover { background-color: #f3f4f6 !important; }

/* Slider */
div[data-testid="stSlider"] [role="slider"] {
  background-color: var(--red) !important;
  border: 2px solid var(--red) !important;
}
div[data-testid="stSlider"] div[data-baseweb="slider"] > div > div > div:first-child {
  background-color: var(--red) !important;
}

/* White cards matching reference — targets st.container(key="card_*") so Streamlit 1.69 ALWAYS gets crisp padding */
div[data-testid="stForm"] {
  border: none !important;
  padding: 0 !important;
  background: transparent !important;
}
div[class*="st-key-card_"] {
  background-color: var(--surface) !important;
  border: 1px solid var(--line) !important;
  box-shadow: 0 2px 10px rgba(17, 24, 39, 0.03) !important;
  padding: 1.1rem 1.35rem !important;
  box-sizing: border-box !important;
  overflow: hidden !important;
}
/* Tighter padding on compact New Screening cards so everything stays on 1 fixed viewport */
div[class*="st-key-card_ns_"] {
  padding: 0.85rem 1.15rem !important;
}
div[data-testid="stExpander"] {
  border: 1px solid var(--line) !important;
  background: #fafafa !important;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p {
  color: #374151 !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  background: #fafafa !important;
}

/* Default buttons */
div.stButton > button,
div.stDownloadButton > button {
  background-color: #f5f5f7 !important;
  border: 1px solid #e5e7eb !important;
  color: #111827 !important;
  font-weight: 600 !important;
  font-size: 0.83rem !important;
  padding: 0.42rem 0.85rem !important;
  box-shadow: none !important;
  white-space: nowrap !important;
}
div.stButton > button p, div.stDownloadButton > button p {
  color: #111827 !important;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
  background-color: #ebedf2 !important;
  border-color: #d1d5db !important;
}
/* Primary CTA buttons */
div.stButton > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button {
  background-color: #ffffff !important;
  border: 1px solid #d1d5db !important;
  color: #111827 !important;
  box-shadow: 0 1px 4px rgba(17, 24, 39, 0.08) !important;
  font-weight: 700 !important;
}
div.stButton > button[kind="primary"] p {
  color: #111827 !important;
}
div[data-testid="stFormSubmitButton"] > button {
  background-color: #dc2626 !important;
  border: 1px solid #dc2626 !important;
  color: #ffffff !important;
  padding: 0.54rem 1.2rem !important;
  box-shadow: none !important;
}
div[data-testid="stFormSubmitButton"] > button p {
  color: #ffffff !important;
}
div[data-testid="stFormSubmitButton"] > button:hover {
  background-color: #b91c1c !important;
  border-color: #b91c1c !important;
}

/* Top header typography */
.cc-kicker {
  font-size: 0.76rem;
  font-weight: 700;
  color: var(--red);
  letter-spacing: 0.01em;
  margin-bottom: 0.04rem;
}
.cc-page-title {
  font-size: 1.65rem;
  font-weight: 800;
  color: var(--ink);
  letter-spacing: -0.03em;
  line-height: 1.08;
  margin: 0;
}

/* Card typography matching reference */
.cc-label {
  font-size: 0.86rem;
  font-weight: 500;
  color: var(--muted);
}
.cc-card-title {
  font-size: 1.12rem;
  font-weight: 700;
  color: var(--ink);
  letter-spacing: -0.015em;
  margin: 0;
}
.cc-head {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 0.75rem;
  margin-bottom: 0.5rem;
}
.cc-pill-neutral {
  background: #f1f2f5;
  color: #374151;
  font-size: 0.78rem;
  font-weight: 600;
  padding: 0.28rem 0.65rem;
  white-space: nowrap;
}
.cc-pill-risk {
  font-size: 0.82rem;
  font-weight: 700;
  padding: 0.28rem 0.7rem;
  white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.cc-big-stat {
  font-size: 2.55rem;
  font-weight: 800;
  color: var(--ink);
  letter-spacing: -0.035em;
  line-height: 1.08;
  margin: 0.25rem 0 0.2rem 0;
  font-variant-numeric: tabular-nums;
}
.cc-sub {
  font-size: 0.86rem;
  color: var(--muted);
}

/* Segmented horizontal ratio bar */
.cc-seg {
  display: flex;
  gap: 5px;
  width: 100%;
  height: 10px;
  margin: 1rem 0 1.05rem 0;
}

/* 2x2 dot legend */
.cc-legend {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 0.7rem 1.8rem;
  font-size: 0.88rem;
}
.cc-leg-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
}
.cc-dot {
  display: inline-block;
  width: 8px;
  height: 8px;
  margin-right: 0.45rem;
  vertical-align: middle;
}

/* Inline stats beneath chart */
.cc-inline-stats {
  display: flex;
  gap: 1.4rem;
  flex-wrap: wrap;
  font-size: 0.84rem;
  color: var(--muted);
  margin-top: 0.5rem;
  padding-top: 0.65rem;
  border-top: 1px solid #f2f3f5;
}
.cc-inline-stats strong {
  color: var(--ink);
  font-weight: 700;
  font-variant-numeric: tabular-nums;
}

/* Recent screenings rows (sharp square initial badge) */
.cc-rec {
  display: flex;
  align-items: center;
  gap: 0.85rem;
  padding: 0.22rem 0;
}
.cc-avatar {
  width: 40px;
  height: 40px;
  display: flex;
  align-items: center;
  justify-content: center;
  color: #ffffff;
  font-weight: 800;
  font-size: 1rem;
  flex-shrink: 0;
}
.cc-rec-mid { flex: 1; min-width: 0; }
.cc-rec-name {
  font-size: 0.96rem;
  font-weight: 700;
  color: var(--ink);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.cc-rec-meta {
  font-size: 0.8rem;
  color: var(--muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}
.cc-rec-score { text-align: right; flex-shrink: 0; }
.cc-rec-pct { font-size: 0.98rem; font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1.15; }
.cc-rec-tier { font-size: 0.76rem; color: var(--muted); }

/* Form step heading */
.cc-step {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin: 0.42rem 0 0.18rem 0;
  padding-top: 0.42rem;
  border-top: 1px solid var(--line);
}
.cc-step-first {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin: 0 0 0.18rem 0;
}
.cc-step-num {
  background: var(--red-soft);
  color: var(--red);
  font-size: 0.68rem;
  font-weight: 800;
  padding: 0.12rem 0.38rem;
}
.cc-step-txt { font-size: 0.88rem; font-weight: 700; color: var(--ink); }
.cc-step-sub { font-size: 0.74rem; color: var(--muted); margin-left: auto; }

/* Side kv list */
.cc-kv {
  display: flex;
  justify-content: space-between;
  padding: 0.25rem 0;
  border-bottom: 1px solid #f2f3f5;
  font-size: 0.82rem;
}
.cc-kv:last-child { border-bottom: none; }

/* KPI tiles */
.cc-kpi-row {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.7rem;
  margin-bottom: 0.95rem;
}
.cc-kpi-card {
  background: #ffffff;
  border: 1px solid var(--line);
  padding: 0.85rem 1rem;
  box-shadow: 0 1px 4px rgba(17, 24, 39, 0.03);
}
.cc-kpi-lbl { font-size: 0.76rem; color: var(--muted); font-weight: 600; }
.cc-kpi-val { font-size: 1.55rem; font-weight: 800; color: var(--ink); font-variant-numeric: tabular-nums; margin-top: 0.1rem; }

/* Vitals tiles */
.cc-vital-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; width: 100%; box-sizing: border-box; }
.cc-vital-tile { background: #f8f9fb; border: 1px solid var(--line); padding: 0.7rem 0.8rem; min-width: 0; overflow: hidden; box-sizing: border-box; }
.cc-vital-lbl { font-size: 0.73rem; color: var(--muted); font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cc-vital-val { font-size: 1.25rem; font-weight: 800; color: var(--ink); font-variant-numeric: tabular-nums; line-height: 1.2; margin: 0.1rem 0; }
.cc-vital-ref { font-size: 0.72rem; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* Factor bars */
.cc-f-row { padding: 0.44rem 0; border-bottom: 1px solid #f2f3f5; }
.cc-f-row:last-child { border-bottom: none; }
.cc-f-top { display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 0.25rem; }
.cc-f-track { width: 100%; height: 6px; background: #edeef2; }
.cc-f-fill { height: 6px; }

/* Table */
.cc-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 0.4rem; }
.cc-table th {
  text-align: left; font-size: 0.74rem; color: var(--muted); font-weight: 700;
  border-bottom: 1px solid var(--line); padding: 0.5rem 0.45rem; white-space: nowrap;
}
.cc-table td { padding: 0.52rem 0.45rem; border-bottom: 1px solid #f2f3f5; color: var(--ink); font-variant-numeric: tabular-nums; white-space: nowrap; }
.cc-table tr.cc-hi td { background: var(--red-soft); font-weight: 700; }
.cc-num { text-align: right !important; }

/* Model card */
.cc-m-card {
  background: #ffffff;
  border: 1px solid var(--line);
  padding: 1.05rem 1.2rem;
  margin-top: 0.5rem;
  box-shadow: 0 2px 8px rgba(17, 24, 39, 0.03);
}
div[class*="st-key-card_models_eval"] {
  margin-top: 1.15rem !important;
}
/* Consistent crisp breathing room below the page title on EVERY view */
div[class*="st-key-card_dash_summary"],
div[class*="st-key-card_dash_latest"],
div[class*="st-key-card_ns_form"],
div[class*="st-key-card_ns_model"],
div[class*="st-key-card_rep_header"],
div[class*="st-key-card_rep_empty"],
div[class*="st-key-card_hist_empty"],
.cc-kpi-row {
  margin-top: 0.95rem !important;
}
.cc-m-best { border-top: 3px solid var(--red); }

.cc-footer {
  font-size: 0.76rem;
  color: var(--muted);
  margin-top: 0.55rem;
  padding-top: 0.45rem;
  border-top: 1px solid var(--line);
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 0.5rem;
}

@media (max-width: 820px) {
  .cc-kpi-row { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
  .cc-step-sub { display: none; }
}

/* Unified smooth fade-in transition — whole page appears together at once */
@keyframes ccFadeIn {
  0%   { opacity: 0; }
  100% { opacity: 1; }
}
@keyframes ccProgress {
  0%   { transform: scaleX(0); }
  100% { transform: scaleX(1); }
}
@keyframes ccPulseDraw {
  0%   { stroke-dashoffset: 160; opacity: 0.35; }
  50%  { opacity: 1; }
  100% { stroke-dashoffset: 0; opacity: 0.85; }
}
@keyframes ccOverlayFade {
  0%   { opacity: 0; }
  100% { opacity: 1; }
}

.block-container {
  animation: ccFadeIn 0.24s ease-out both;
}

div.stButton > button,
div.stDownloadButton > button,
div[data-testid="stFormSubmitButton"] > button {
  transition: background-color 160ms ease, border-color 160ms ease, box-shadow 160ms ease, transform 120ms ease !important;
}
div.stButton > button:active,
div.stDownloadButton > button:active,
div[data-testid="stFormSubmitButton"] > button:active {
  transform: translateY(1px) !important;
}

/* Minimal full-screen screening transition overlay */
.cc-loader-overlay {
  position: fixed;
  inset: 0;
  z-index: 99999;
  background: rgba(245, 245, 247, 0.95);
  backdrop-filter: blur(4px);
  display: flex;
  align-items: center;
  justify-content: center;
  animation: ccOverlayFade 0.18s ease both;
}
.cc-loader-card {
  background: #ffffff;
  border: 1px solid #e5e7eb;
  box-shadow: 0 12px 32px rgba(17, 24, 39, 0.08);
  padding: 2rem 2.6rem;
  width: 360px;
  max-width: 90vw;
  text-align: center;
}
.cc-loader-ecg {
  stroke-dasharray: 160;
  stroke-dashoffset: 160;
  animation: ccPulseDraw 0.95s ease-in-out infinite;
}
.cc-loader-title {
  font-size: 1.05rem;
  font-weight: 700;
  color: #111827;
  margin-top: 0.85rem;
  letter-spacing: -0.01em;
}
.cc-loader-sub {
  font-size: 0.82rem;
  color: #6b7280;
  margin-top: 0.25rem;
}
.cc-loader-track {
  width: 100%;
  height: 3px;
  background: #eceef2;
  margin-top: 1.25rem;
  overflow: hidden;
}
.cc-loader-bar {
  width: 100%;
  height: 3px;
  background: #dc2626;
  transform-origin: left center;
  animation: ccProgress 0.85s cubic-bezier(0.22, 1, 0.36, 1) forwards;
}
</style>""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached model & data helpers
# ---------------------------------------------------------------------------
@st.cache_resource
def load_bundle():
    df = load_data()
    Xtr, Xte, ytr, yte = split(df)
    models = build_models()
    cv_val = cross_val(models, Xtr, ytr)
    cv_splitter = StratifiedKFold(5, shuffle=True, random_state=42)
    train_acc = {}
    for n, m in models.items():
        res = cross_validate(m, Xtr, ytr, cv=cv_splitter, scoring=["accuracy"], return_train_score=True)
        train_acc[n] = float(res["train_accuracy"].mean())
        m.fit(Xtr, ytr)
    basic_model = build_models()["Logistic Regression"].fit(Xtr[BASIC_COLS], ytr)
    return df, models, basic_model, cv_val, train_acc, Xtr, Xte, ytr, yte


def risk_level(prob: float, threshold: float):
    if prob >= threshold:
        return "High Risk", "#dc2626", "#fef2f2"
    return "Low Risk", "#10b981", "#ecfdf5"


def explain(model_name: str, model, patient: dict, Xtr: pd.DataFrame):
    row = pd.DataFrame([patient])[Xtr.columns].astype(float)
    imputer, scaler, clf = model.steps[0][1], model.steps[1][1], model.steps[2][1]
    if model_name == "Logistic Regression":
        unit = "log-odds"
        z = scaler.transform(imputer.transform(row))[0]
        contribs = clf.coef_[0] * z
    else:
        unit = "prob delta"
        base_prob = float(model.predict_proba(row)[0, 1])
        medians = imputer.statistics_
        contribs = []
        for i in range(len(Xtr.columns)):
            alt = row.copy()
            alt.iloc[0, i] = medians[i]
            contribs.append(base_prob - float(model.predict_proba(alt)[0, 1]))
        contribs = np.array(contribs)
    max_abs = float(np.max(np.abs(contribs))) or 1.0
    out = []
    for col, val in zip(Xtr.columns, contribs):
        lbl, fmt = FEATURE_INFO[col]
        out.append({"col": col, "label": lbl, "value": fmt(patient[col]), "contrib": float(val), "bar_pct": abs(float(val)) / max_abs * 100.0})
    out.sort(key=lambda d: abs(d["contrib"]), reverse=True)
    return unit, out


def evaluate_patient(label: str, patient: dict, model_name: str, threshold: float, models, basic_model, Xtr):
    df_p = pd.DataFrame([patient])[Xtr.columns].astype(float)
    prob = float(models[model_name].predict_proba(df_p)[0, 1])
    basic_prob = float(basic_model.predict_proba(df_p[BASIC_COLS])[0, 1])
    unit, factors = explain(model_name, models[model_name], patient, Xtr)
    tier, color, soft_bg = risk_level(prob, threshold)
    return {
        "id": datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "label": label.strip() or "Patient",
        "patient": dict(patient),
        "model": model_name,
        "threshold": threshold,
        "prob": prob,
        "basic_prob": basic_prob,
        "tier": tier,
        "color": color,
        "soft_bg": soft_bg,
        "unit": unit,
        "factors": factors,
    }


HISTORY_FILE = Path(__file__).resolve().parent / "screening_history.json"


def load_history() -> list:
    if not HISTORY_FILE.exists():
        return []
    try:
        data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_history(items: list) -> None:
    try:
        HISTORY_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")
    except Exception:
        pass


def make_pdf_report(rec: dict, df: pd.DataFrame) -> bytes:
    """Generate a formal A4 hospital-style diagnostic PDF report for CardioCheck."""
    p = rec["patient"]
    rid = f"CC-{str(rec.get('id', '00000000'))[-8:]}"
    ts = rec.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M"))

    fig = plt.figure(figsize=(8.27, 11.69), facecolor="#ffffff")
    bg = fig.add_axes([0, 0, 1, 1], frameon=False)
    bg.set_xlim(0, 100)
    bg.set_ylim(0, 141.4)
    bg.axis("off")

    # Formal top header (no loud banner — crisp double rule)
    bg.text(6.5, 132.5, "CARDIOCHECK SCREENING REPORT", fontsize=17.5, fontweight="bold", color="#0f172a")
    bg.text(6.5, 129.0, "Coronary Artery Disease Risk Assessment  ·  Cleveland Clinical Cohort (n = 303)", fontsize=8.4, color="#64748b")

    bg.text(93.5, 133.5, f"Report ID:       {rid}", fontsize=7.8, color="#334155", ha="right", family="monospace")
    bg.text(93.5, 131.0, f"Date Screened:   {ts}", fontsize=7.8, color="#334155", ha="right", family="monospace")
    bg.text(93.5, 128.5, f"Active Model:    {rec['model']}", fontsize=7.8, color="#334155", ha="right", family="monospace")

    bg.plot([6.5, 93.5], [126.2, 126.2], color="#0f172a", linewidth=1.1)
    bg.plot([6.5, 93.5], [125.4, 125.4], color="#cbd5e1", linewidth=0.6)

    # Section 1: Patient Demographics & Screening Details
    bg.text(6.5, 121.6, "PATIENT DEMOGRAPHICS & SCREENING DETAILS", fontsize=7.8, fontweight="bold", color="#334155")
    bg.plot([6.5, 93.5], [120.2, 120.2], color="#0f172a", linewidth=1.0)

    demo_rows = [
        ("Patient Name:", str(rec["label"])[:28], "Age / Sex:", f"{int(p['age'])} yrs / {'M' if int(p['sex'])==1 else 'F'}"),
        ("Chest Pain Type:", CP_MAP[int(p["cp"])], "Alert Cutoff:", f"{rec['threshold']:.0%}"),
        ("Resting ECG:", RESTECG_MAP[int(p["restecg"])], "Thalassemia Scan:", THAL_MAP[int(p["thal"])]),
    ]
    for i, (k1, v1, k2, v2) in enumerate(demo_rows):
        y = 117.1 - i * 4.2
        bg.text(6.5, y, k1, fontsize=8.0, color="#64748b")
        bg.text(21.5, y, v1, fontsize=8.2, fontweight="bold", color="#0f172a")
        bg.text(53.0, y, k2, fontsize=8.0, color="#64748b")
        bg.text(69.0, y, v2, fontsize=8.2, fontweight="bold", color="#0f172a")
        bg.plot([6.5, 93.5], [y - 1.5, y - 1.5], color="#eceef2", linewidth=0.6)

    bg.text(6.5, 104.5, "Clinical Context:", fontsize=8.0, color="#64748b")
    bg.text(21.5, 104.5, "Educational pre-screening evaluated across 13 UCI Cleveland clinical attributes (imputed & scaled).", fontsize=7.9, color="#334155")
    bg.plot([6.5, 93.5], [102.9, 102.9], color="#eceef2", linewidth=0.6)

    # Section 2: 4-Column Clinical Parameters & Risk Analysis Table
    bg.text(6.5, 99.0, "CLINICAL PARAMETERS & RISK ANALYSIS", fontsize=7.8, fontweight="bold", color="#334155")
    bg.plot([6.5, 93.5], [97.6, 97.6], color="#0f172a", linewidth=1.1)
    bg.add_patch(Rectangle((6.5, 93.8), 87.0, 3.7, facecolor="#eceef2", edgecolor="none"))

    c_x = [7.4, 34.5, 50.0, 92.6]
    bg.text(c_x[0], 95.1, "PARAMETER", fontsize=7.4, fontweight="bold", color="#1e293b")
    bg.text(c_x[1], 95.1, "RESULT", fontsize=7.4, fontweight="bold", color="#1e293b")
    bg.text(c_x[2], 95.1, "REFERENCE / METHOD", fontsize=7.4, fontweight="bold", color="#1e293b")
    bg.text(c_x[3], 95.1, "INTERPRETATION", fontsize=7.4, fontweight="bold", color="#1e293b", ha="right")

    bp = int(p["trestbps"])
    ch = int(p["chol"])
    hr = int(p["thalach"])
    op = float(p["oldpeak"])
    ca = int(p["ca"])
    ex = int(p["exang"])
    sl = SLOPE_MAP[int(p["slope"])]

    bp_int, bp_col = ("Within Range", "#059669") if bp < 130 else ("Borderline" if bp < 140 else "Elevated", "#d97706" if bp < 140 else "#dc2626")
    ch_int, ch_col = ("Desirable", "#059669") if ch < 200 else ("Borderline" if ch < 240 else "High", "#d97706" if ch < 240 else "#dc2626")
    hr_int, hr_col = ("Above Avg", "#059669") if hr >= df["thalach"].mean() else ("Below Avg", "#d97706")
    op_int, op_col = ("Normal", "#059669") if op < 1.0 else ("Borderline" if op < 2.0 else "Elevated", "#d97706" if op < 2.0 else "#dc2626")
    ex_int, ex_col = ("Abnormal", "#dc2626") if (ex == 1 or int(p["slope"]) >= 2) else ("Normal", "#059669")
    ca_int, ca_col = ("None Seen", "#059669") if ca == 0 else (f"{ca} Vessel(s)", "#dc2626")
    diff_pp = (rec["prob"] - rec["basic_prob"]) * 100
    basic_int = "Lower" if diff_pp > 5 else ("Higher" if diff_pp < -5 else "Similar")

    lab_rows = [
        ("Full Screening Risk Score", f"{rec['prob']:.1%}", f"13-input {rec['model']} (>={rec['threshold']:.0%} High)", rec["tier"], rec["color"], True),
        ("Basic Clinic Estimate", f"{rec['basic_prob']:.1%}", "7-input Logistic Regression (no scan)", basic_int, "#475569", False),
        ("Resting Blood Pressure", f"{bp} mm Hg", "Typical Normal: < 130 mm Hg", bp_int, bp_col, False),
        ("Serum Cholesterol", f"{ch} mg/dl", "Desirable: < 200 mg/dl", ch_int, ch_col, False),
        ("Fasting Sugar > 120 mg/dl", YN_MAP[int(p["fbs"])], "Standard Threshold: <= 120 mg/dl", "Normal" if int(p["fbs"]) == 0 else "Elevated", "#059669" if int(p["fbs"]) == 0 else "#d97706", False),
        ("Max Exercise Heart Rate", f"{hr} bpm", f"Cohort Avg: {df['thalach'].mean():.0f} bpm", hr_int, hr_col, False),
        ("ST Depression (oldpeak)", f"{op:.1f}", "Rest-to-Stress Ref: < 1.0", op_int, op_col, False),
        ("Exercise Angina / ST Slope", f"{YN_MAP[ex]} / {sl}", "Treadmill Stress ECG Response", ex_int, ex_col, False),
        ("Major Vessels Colored (ca)", str(ca), "Fluoroscopy Count: 0 - 3 vessels", ca_int, ca_col, False),
    ]

    for i, (param, res, ref, interp, icol, bold_row) in enumerate(lab_rows):
        y = 90.2 - i * 4.35
        if bold_row:
            bg.add_patch(Rectangle((6.5, y - 1.45), 87.0, 4.15, facecolor="#f8fafc", edgecolor="none"))
        bg.text(c_x[0], y, param, fontsize=8.0, fontweight="bold" if bold_row else "normal", color="#0f172a")
        bg.text(c_x[1], y, res, fontsize=8.0, fontweight="bold", color=rec["color"] if bold_row else "#0f172a", family="monospace")
        bg.text(c_x[2], y, ref, fontsize=7.6, color="#64748b")
        bg.text(c_x[3], y, interp, fontsize=7.9, fontweight="bold", color=icol, ha="right")
        bg.plot([6.5, 93.5], [y - 1.55, y - 1.55], color="#e5e7eb", linewidth=0.6)

    # Section 3: Fine-grid Risk Factor Contribution Chart
    bg.text(6.5, 49.0, f"KEY RISK FACTOR CONTRIBUTIONS ({rec['unit'].upper()} VS. TRAINING AVERAGE)", fontsize=7.8, fontweight="bold", color="#334155")
    bg.text(93.5, 49.0, "Red: Raises Risk   |   Green: Lowers Risk", fontsize=7.2, color="#64748b", ha="right")

    top_f = [f for f in rec["factors"][:8] if abs(f["contrib"]) > 0.0005][::-1]
    ax_f = fig.add_axes([0.275, 0.165, 0.655, 0.165])
    ax_f.set_facecolor("#fbfcfd")
    if top_f:
        f_labels = [f"{f['label']} ({f['value']})" for f in top_f]
        f_vals = [f["contrib"] for f in top_f]
        f_cols = ["#dc2626" if v > 0 else "#059669" for v in f_vals]
        ax_f.barh(f_labels, f_vals, height=0.56, color=f_cols, edgecolor="none", zorder=3)
        ax_f.axvline(0, color="#0f172a", linewidth=1.0, zorder=4)
        span = max(abs(min(f_vals)), abs(max(f_vals))) * 1.28
        ax_f.set_xlim(-span, span)
        ax_f.xaxis.grid(True, color="#e2e8f0", linewidth=0.6, linestyle="-", zorder=0)
        ax_f.yaxis.grid(True, color="#eef2f6", linewidth=0.5, zorder=0)
        ax_f.tick_params(axis="y", labelsize=7.4, colors="#1e293b", length=0, pad=5)
        ax_f.tick_params(axis="x", labelsize=7.0, colors="#64748b", length=0)
        for v, idx_y in zip(f_vals, range(len(f_vals))):
            off = span * 0.03 * (1 if v >= 0 else -1)
            ax_f.text(v + off, idx_y, f"{'+' if v > 0 else ''}{v:.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=6.6, color="#334155", fontweight="bold")
        for sp in ax_f.spines.values():
            sp.set_color("#cbd5e1")
            sp.set_linewidth(0.7)
    else:
        ax_f.text(0.5, 0.5, "No major individual factor shifts relative to training average.", ha="center", va="center", fontsize=8.5, color="#64748b")
        ax_f.set_xticks([])
        ax_f.set_yticks([])

    # Summary Note paragraph (clean hospital-report prose)
    bg.plot([6.5, 93.5], [20.2, 20.2], color="#cbd5e1", linewidth=0.8)
    top_name = rec["factors"][0]["label"] if rec["factors"] else "none"
    if rec["prob"] >= rec["threshold"]:
        advice = "This result flags an elevated estimate; formal clinical evaluation by a physician is recommended."
    elif rec["prob"] >= max(0.0, rec["threshold"] - 0.15):
        advice = "This result sits near the cutoff; reviewing modifiable risk factors with a doctor is advisable."
    else:
        advice = "No immediate flag is raised, though routine cardiovascular checkups remain recommended."

    # True full-width justified Summary Note (exact alignment from x=6.5 to x=93.5)
    full_note = (
        f"Summary Note: Screening for {rec['label']} shows {rec['tier']} ({rec['prob']:.1%} estimated chance; "
        f"Basic 7-input clinic estimate: {rec['basic_prob']:.1%}). Entered BP is {bp} mm Hg, cholesterol is "
        f"{ch} mg/dl, and peak heart rate is {hr} bpm. The strongest factor influencing this result is "
        f"{top_name}. {advice}"
    )
    # Reuse a single text artist to measure exact word widths fast
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = bg.transData.inverted()
    target_w = 87.0  # exact width between x=6.5 and x=93.5
    probe = bg.text(0, 0, "", fontsize=7.8, color="#334155")

    def measure_w(s: str) -> float:
        probe.set_text(s)
        bb = probe.get_window_extent(renderer=renderer)
        return inv.transform((bb.x1, bb.y0))[0] - inv.transform((bb.x0, bb.y0))[0]

    words = full_note.split()
    lines_w = []
    cur = []
    for word in words:
        trial = " ".join(cur + [word])
        if cur and measure_w(trial) > target_w:
            lines_w.append(cur)
            cur = [word]
        else:
            cur.append(word)
    if cur:
        lines_w.append(cur)

    # Pre-measure every word width once
    line_step = 2.65
    y_start = 16.5 if len(lines_w) <= 3 else 17.2
    for li, lw in enumerate(lines_w[:4]):
        y_pos = y_start - li * line_step
        is_last = li == len(lines_w) - 1 or len(lw) == 1
        if is_last:
            bg.text(6.5, y_pos, " ".join(lw), fontsize=7.8, color="#334155")
        else:
            word_widths = [measure_w(w) for w in lw]
            extra_gap = (target_w - sum(word_widths)) / (len(lw) - 1)
            cx = 6.5
            for w_txt, ww in zip(lw, word_widths):
                bg.text(cx, y_pos, w_txt, fontsize=7.8, color="#334155")
                cx += ww + extra_gap
    probe.remove()

    # Formal Bottom Footer
    bg.plot([6.5, 93.5], [8.5, 8.5], color="#0f172a", linewidth=0.9)
    bg.text(6.5, 6.2, f"Pipeline: SimpleImputer(median) + StandardScaler + {rec['model']}  |  Cleveland UCI Dataset (n = 303)", fontsize=7.0, color="#64748b")
    bg.text(6.5, 4.1, "Educational pre-screening only — confirm any medical decision with a qualified cardiologist.", fontsize=6.9, color="#94a3b8")
    bg.text(93.5, 6.2, f"Report {rid}", fontsize=7.1, color="#475569", ha="right", family="monospace")

    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=64)
def cached_pdf_report(rec_id: str, rec_json: str) -> bytes:
    """Cache generated PDF bytes per record so reloads are instant."""
    rec = json.loads(rec_json)
    df_cached = load_bundle()[0]
    return make_pdf_report(rec, df_cached)


# ---------------------------------------------------------------------------
# Minimal, publication-clean matplotlib visuals
# ---------------------------------------------------------------------------
def plot_age_risk(df: pd.DataFrame):
    bins = [0, 44, 54, 64, 120]
    labels = ["<45", "45–54", "55–64", "65+"]
    tmp = df.assign(group=pd.cut(df["age"], bins=bins, labels=labels))
    rates = tmp.groupby("group", observed=False)["target"].mean() * 100
    counts = tmp.groupby("group", observed=False)["target"].size()

    fig, ax = plt.subplots(figsize=(5.6, 2.05), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    colors = ["#d1d5db", "#5b6ef5", "#f59e0b", "#dc2626"]
    bars = ax.bar(labels, rates.values, width=0.38, color=colors, edgecolor="none", zorder=3)
    for bar, r, n in zip(bars, rates.values, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 2.5, f"{r:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#111827")
        ax.text(bar.get_x() + bar.get_width() / 2, -13, f"n={n}", ha="center", va="top", fontsize=7.2, color="#9ca3af")
    ax.set_ylim(0, 88)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0, pad=5, labelsize=8.5, colors="#374151")
    for sp in ("top", "left", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#eceef2")
    fig.subplots_adjust(bottom=0.26, top=0.9, left=0.04, right=0.96)
    return fig


def plot_cohort_position(models, model_name: str, Xte: pd.DataFrame, yte: pd.Series, threshold: float, highlight_prob=None, highlight_color="#dc2626"):
    """Clean real distribution of predicted risk probabilities on the 61 unseen test patients."""
    probs = models[model_name].predict_proba(Xte)[:, 1] * 100
    p_healthy = probs[yte == 0]
    p_disease = probs[yte == 1]

    fig, ax = plt.subplots(figsize=(6.4, 2.0), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafafa")
    bins = np.linspace(0, 100, 13)
    ax.hist(p_healthy, bins=bins, alpha=0.72, color="#10b981", label="No disease (test)", edgecolor="#ffffff", linewidth=0.8, zorder=3)
    ax.hist(p_disease, bins=bins, alpha=0.72, color="#dc2626", label="Disease (test)", edgecolor="#ffffff", linewidth=0.8, zorder=3)

    ax.axvline(threshold * 100, color="#111827", linestyle="--", linewidth=1.1, zorder=4)
    if highlight_prob is not None:
        xp = highlight_prob * 100
        ax.axvline(xp, color=highlight_color, linewidth=2.3, zorder=5)
        ax.text(min(max(xp, 10), 90), ax.get_ylim()[1] * 0.94, f"Patient {xp:.1f}%", ha="center", va="top", fontsize=7.6, fontweight="bold", color=highlight_color,
                bbox=dict(boxstyle="square,pad=0.2", facecolor="#ffffff", edgecolor=highlight_color, linewidth=0.9))

    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"], fontsize=7.6, color="#6b7280")
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    ax.yaxis.grid(False)
    for sp in ("top", "left", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#e5e7eb")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.18))
    fig.tight_layout(pad=0.45)
    return fig


def plot_gauge(prob: float, threshold: float, color: str):
    fig, ax = plt.subplots(figsize=(3.5, 2.0), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    mod_start = max(0.0, threshold - 0.15)
    for z0, z1, zc in [(0.0, mod_start, "#d1fae5"), (mod_start, threshold, "#d1fae5"), (threshold, 1.0, "#fee2e2")]:
        ax.add_patch(Wedge((0, 0), 1.0, 180 - z1 * 180, 180 - z0 * 180, width=0.20, facecolor=zc, edgecolor="#ffffff", linewidth=1.3))
    ax.add_patch(Wedge((0, 0), 1.0, 180 - prob * 180, 180, width=0.20, facecolor=color, edgecolor="none"))
    ct = np.deg2rad(180 - threshold * 180)
    ax.plot([0.75 * np.cos(ct), 1.04 * np.cos(ct)], [0.75 * np.sin(ct), 1.04 * np.sin(ct)], color="#111827", linewidth=1.9, zorder=5)
    ax.text(1.14 * np.cos(ct), 1.14 * np.sin(ct), f"{threshold:.0%}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111827")
    ax.text(0, 0.25, f"{prob:.1%}", ha="center", va="center", fontsize=19, fontweight="bold", color=color)
    ax.text(0, 0.04, "estimated risk", ha="center", va="center", fontsize=7.6, color="#6b7280")
    ax.text(-0.98, -0.1, "0%", ha="center", fontsize=7, color="#9ca3af")
    ax.text(0.98, -0.1, "100%", ha="center", fontsize=7, color="#9ca3af")
    ax.set_xlim(-1.26, 1.26)
    ax.set_ylim(-0.2, 1.26)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.15)
    return fig


def plot_compare_bars(prob: float, basic_prob: float, threshold: float, color: str):
    fig, ax = plt.subplots(figsize=(4.4, 2.0), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafafa")
    labels = ["Basic clinic\n(7 inputs)", "Full screening\n(13 inputs)"]
    vals = [basic_prob * 100, prob * 100]
    cutoff = threshold * 100
    bars = ax.barh(labels, vals, height=0.44, color=["#6b7280", color], edgecolor="none", zorder=3)
    ax.plot([cutoff, cutoff], [-0.5, 1.48], color="#111827", linestyle="--", linewidth=1.2, zorder=4)
    ax.text(cutoff, 1.54, f"Cutoff {threshold:.0%}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111827")
    for bar, v in zip(bars, vals):
        # Put label inside the bar when near right edge OR near the dashed cutoff line
        inside = (v >= 22) and (v >= 78 or (v < cutoff and cutoff - v < 18))
        ax.text(
            v - 2.2 if inside else v + 1.8,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.1f}%",
            va="center",
            ha="right" if inside else "left",
            fontsize=8.3,
            fontweight="bold",
            color="#ffffff" if inside else "#111827",
            zorder=5,
        )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.52, 1.88)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.5, color="#6b7280")
    ax.tick_params(axis="y", labelsize=8, colors="#111827", length=0, pad=6)
    ax.tick_params(axis="x", length=0)
    ax.xaxis.grid(True, color="#eceef2", linewidth=0.7, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#e5e7eb")
    fig.tight_layout(pad=0.9)
    return fig


def plot_cm(yte, pred):
    cm = confusion_matrix(yte, pred)
    fig, ax = plt.subplots(figsize=(3.3, 2.25), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.imshow(cm, cmap="Reds", vmin=0, vmax=max(int(cm.max()), 1))
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No disease", "Disease"], fontsize=7.6, color="#111827")
    ax.set_yticklabels(["No disease", "Disease"], fontsize=7.6, color="#111827")
    ax.set_xlabel("Predicted", fontsize=7.6, color="#6b7280", labelpad=4)
    ax.set_ylabel("Actual", fontsize=7.6, color="#6b7280", labelpad=4)
    mid = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12, fontweight="bold", color="#ffffff" if cm[i, j] > mid else "#111827")
    for sp in ax.spines.values():
        sp.set_color("#e5e7eb")
    ax.tick_params(length=0)
    fig.tight_layout(pad=0.35)
    return fig


def plot_cv_bars(cv_val: pd.DataFrame, train_acc: dict):
    names = list(cv_val.index)
    short = ["Log. Reg.", "Tree", "Forest"]
    tr = [train_acc[n] * 100 for n in names]
    va = [cv_val.loc[n, "accuracy"] * 100 for n in names]
    x = np.arange(len(names))
    w = 0.34
    fig, ax = plt.subplots(figsize=(3.9, 2.25), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#fafafa")
    ax.bar(x - w / 2, tr, width=w, label="Train", color="#d1d5db", zorder=3)
    ax.bar(x + w / 2, va, width=w, label="5-fold CV", color="#dc2626", zorder=3)
    for i in range(len(names)):
        ax.text(x[i] - w / 2, tr[i] + 1.4, f"{tr[i]:.0f}%", ha="center", fontsize=7.2, color="#4b5563", fontweight="bold")
        ax.text(x[i] + w / 2, va[i] + 1.4, f"{va[i]:.0f}%", ha="center", fontsize=7.2, color="#dc2626", fontweight="bold")
    ax.set_ylim(50, 114)
    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=7.9, color="#111827", fontweight="bold")
    ax.set_yticks([60, 80, 100])
    ax.set_yticklabels(["60%", "80%", "100%"], fontsize=7.2, color="#6b7280")
    ax.tick_params(length=0)
    ax.yaxis.grid(True, color="#eceef2", linewidth=0.7, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#e5e7eb")
    ax.legend(frameon=False, fontsize=7.2, ncol=2, loc="upper left")
    fig.tight_layout(pad=0.35)
    return fig


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Fast cached inline base64 PNG chart helpers (zero /media/ round-trips!)
# ---------------------------------------------------------------------------
def _fig_img(fig, max_h_px: int | None = None) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="#ffffff")
    plt.close(fig)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    h_style = f"max-height:{max_h_px}px; width:auto; max-width:100%; margin:0 auto;" if max_h_px else "width:100%; height:auto;"
    return f'<img src="data:image/png;base64,{b64}" style="display:block; {h_style}" alt="chart"/>'


@st.cache_data(show_spinner=False)
def cached_age_img() -> str:
    return _fig_img(plot_age_risk(load_bundle()[0]))


@st.cache_data(show_spinner=False)
def cached_cohort_img(model_name: str, threshold: float, highlight_prob: float | None, highlight_color: str) -> str:
    _, models, _, _, _, _, Xte, _, yte = load_bundle()
    return _fig_img(plot_cohort_position(models, model_name, Xte, yte, threshold, highlight_prob, highlight_color))


@st.cache_data(show_spinner=False)
def cached_gauge_img(prob: float, threshold: float, color: str) -> str:
    return _fig_img(plot_gauge(prob, threshold, color))


@st.cache_data(show_spinner=False)
def cached_compare_img(prob: float, basic_prob: float, threshold: float, color: str) -> str:
    return _fig_img(plot_compare_bars(prob, basic_prob, threshold, color))


@st.cache_data(show_spinner=False)
def cached_cm_img(model_name: str, threshold: float) -> str:
    _, models, _, _, _, _, Xte, _, yte = load_bundle()
    pred_te = models[model_name].predict_proba(Xte)[:, 1] >= threshold
    return _fig_img(plot_cm(yte, pred_te))


@st.cache_data(show_spinner=False)
def cached_cv_img() -> str:
    _, _, _, cv_val, train_acc, _, _, _, _ = load_bundle()
    return _fig_img(plot_cv_bars(cv_val, train_acc))


# Load bundle & session state
# ---------------------------------------------------------------------------
df, models, basic_model, cv_val, train_acc, Xtr, Xte, ytr, yte = load_bundle()

VALID_PAGES = {"Dashboard", "New Screening", "History", "Models", "Report"}


def card(name: str, height: int | None = None):
    if height is not None:
        return st.container(key=f"card_{name}", border=False, height=height)
    return st.container(key=f"card_{name}", border=False)


def set_page(pg: str, scroll_top: bool = False, rec_id: str | None = None):
    st.session_state.page = pg
    st.query_params["page"] = pg
    if rec_id is not None:
        st.query_params["id"] = rec_id
    elif pg != "Report" and "id" in st.query_params:
        del st.query_params["id"]
    if scroll_top:
        st.session_state.scroll_top = True


# Restore page + persistent disk history on browser reload (F5 / Ctrl+R)
_qp_page = st.query_params.get("page", "Dashboard")
if "page" not in st.session_state:
    st.session_state.page = _qp_page if _qp_page in VALID_PAGES else "Dashboard"
if "history" not in st.session_state:
    st.session_state.history = load_history()

_qp_id = st.query_params.get("id")
if "active_idx" not in st.session_state:
    if st.session_state.history:
        match = next((i for i, r in enumerate(st.session_state.history) if r.get("id") == _qp_id), 0)
        st.session_state.active_idx = match
    else:
        st.session_state.active_idx = None

for key, val in [
    ("draft", dict(DEFAULT_PATIENT)),
    ("draft_name", ""),
    ("model_name", "Logistic Regression"),
    ("threshold", 0.50),
    ("show_all_factors", False),
    ("form_rev", 0),
    ("scroll_top", False),
]:
    if key not in st.session_state:
        st.session_state[key] = val

if st.session_state.scroll_top:
    st.session_state.scroll_top = False
    components.html(
        """<script>(function(){try{var p=window.parent;p.scrollTo(0,0);['section.main','[data-testid="stAppViewContainer"]','.stApp'].forEach(function(s){var el=p.document.querySelector(s);if(el)el.scrollTop=0;});}catch(e){}})();</script>""",
        height=0,
    )

model_name = st.session_state.model_name
threshold = st.session_state.threshold

# ---------------------------------------------------------------------------
# Single-row Reference Header: Left Brand Title | Right Section Switcher + '+'
# ---------------------------------------------------------------------------
hdr_l, hdr_r = st.columns([1.45, 1.3], vertical_alignment="center")
with hdr_l:
    st.markdown(
        f"""<div style="margin-bottom:0.65rem;">
<div class="cc-kicker">CardioCheck Screening</div>
<div class="cc-page-title">{PAGE_TITLES[st.session_state.page]}</div>
</div>""",
        unsafe_allow_html=True,
    )
with hdr_r:
    n1, n2, n3, n4, nplus = st.columns([1.1, 1.35, 0.95, 0.9, 0.48], gap="small")
    nav_defs = [
        (n1, "Dashboard", "Dashboard"),
        (n2, "New Screening", "New Screening"),
        (n3, "History", "History"),
        (n4, "Models", "Models"),
    ]
    for col, lbl, target in nav_defs:
        active_nav = st.session_state.page == target or (st.session_state.page == "Report" and target == "History")
        if col.button(lbl, key=f"nav_{target}", type="primary" if active_nav else "secondary", width="stretch"):
            set_page(target)
            st.rerun()
    if nplus.button("+", key="nav_plus", help="Start a new screening", width="stretch"):
        st.session_state.draft = dict(DEFAULT_PATIENT)
        st.session_state.draft_name = ""
        st.session_state.form_rev += 1
        set_page("New Screening")
        st.rerun()

# ---------------------------------------------------------------------------
# VIEW 1: Dashboard (exact clean 2-column rhythm, 100% CardioCheck data!)
# ---------------------------------------------------------------------------
if st.session_state.page == "Dashboard":
    n_total = len(df)
    n_healthy = int((df["target"] == 0).sum())
    n_disease = int((df["target"] == 1).sum())
    pct_h = n_healthy / n_total * 100
    pct_d = n_disease / n_total * 100

    col_l, col_r = st.columns([1.0, 1.15], gap="medium")

    with col_l:
        # Card 1: Dataset Summary
        with card("dash_summary"):
            st.markdown(
                f"""<div class="cc-head">
<span class="cc-label">Dataset Summary</span>
<span class="cc-pill-neutral">{SHORT_MODEL[model_name]} &middot; 5-Fold CV</span>
</div>
<div class="cc-big-stat">{n_total} Patients</div>
<div class="cc-sub">{n_disease} with heart disease &middot; mean age {df['age'].mean():.1f} yrs &middot; 80/20 split</div>
<div class="cc-seg">
<div style="width:{pct_h:.1f}%; background:#10b981;"></div>
<div style="width:{pct_d:.1f}%; background:#dc2626;"></div>
</div>
<div class="cc-legend">
<div class="cc-leg-row"><span><span class="cc-dot" style="background:#10b981;"></span>No Disease</span><strong>{n_healthy}</strong></div>
<div class="cc-leg-row"><span><span class="cc-dot" style="background:#f59e0b;"></span>CV Accuracy</span><strong>{cv_val.loc[model_name, 'accuracy']:.1%}</strong></div>
<div class="cc-leg-row"><span><span class="cc-dot" style="background:#dc2626;"></span>Heart Disease</span><strong>{n_disease}</strong></div>
<div class="cc-leg-row"><span><span class="cc-dot" style="background:#5b6ef5;"></span>Avg. Max HR</span><strong>{df['thalach'].mean():.0f} bpm</strong></div>
</div>""",
                unsafe_allow_html=True,
            )

        st.write("")
        # Card 2: Disease Rate by Age Group (real dataset insight!)
        with card("dash_age"):
            st.markdown(
                """<div class="cc-head">
<span class="cc-card-title">Heart Disease by Age Group</span>
<span class="cc-sub">Cleveland cohort</span>
</div>""",
                unsafe_allow_html=True,
            )
            st.markdown(cached_age_img(), unsafe_allow_html=True)

    with col_r:
        # Card 3: Latest Screening Distribution / Snapshot
        with card("dash_latest"):
            latest = st.session_state.history[0] if st.session_state.history else None
            if latest:
                lp = latest["patient"]
                l1, l2 = st.columns([2.2, 1.1])
                l1.markdown('<div class="cc-card-title">Latest Screening Risk</div>', unsafe_allow_html=True)
                with l2:
                    st.download_button(
                        "Download PDF",
                        data=cached_pdf_report(latest.get("id", ""), json.dumps(latest, sort_keys=True)),
                        file_name=f"cardiocheck_{latest['label'].lower().replace(' ', '_')}.pdf",
                        mime="application/pdf",
                        width="stretch",
                    )
                st.markdown(
                    f"""<div class="cc-head" style="margin-top:0.2rem;">
<div>
<div style="font-size:1.05rem; font-weight:700; color:#111827;">{html.escape(latest['label'])}</div>
<div class="cc-sub">{int(lp['age'])}y {'M' if lp['sex']==1 else 'F'} &middot; BP {int(lp['trestbps'])} &middot; Chol {int(lp['chol'])} &middot; {CP_MAP[int(lp['cp'])]}</div>
</div>
<span class="cc-pill-risk" style="background:{latest['soft_bg']}; color:{latest['color']};">{latest['prob']:.1%} &middot; {latest['tier']}</span>
</div>""",
                    unsafe_allow_html=True,
                )
                st.markdown(cached_cohort_img(latest["model"], latest["threshold"], round(latest["prob"], 4), latest["color"]), unsafe_allow_html=True)
                top_driver = latest["factors"][0]["label"]
                st.markdown(
                    f"""<div class="cc-inline-stats">
<span>Model: <strong>{SHORT_MODEL[latest['model']]}</strong></span>
<span>Cutoff: <strong>{latest['threshold']:.0%}</strong></span>
<span>Basic 7-in: <strong>{latest['basic_prob']:.1%}</strong></span>
<span>Top Driver: <strong>{html.escape(top_driver)}</strong></span>
</div>""",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """<div class="cc-head">
<span class="cc-card-title">Risk Distribution (Test Set)</span>
<span class="cc-pill-neutral">61 unseen patients</span>
</div>
<div class="cc-sub" style="margin-bottom:0.35rem;">Predicted probability separation by actual outcome. Run a screening to pin a patient on this chart.</div>""",
                    unsafe_allow_html=True,
                )
                st.markdown(cached_cohort_img(model_name, threshold, None, "#dc2626"), unsafe_allow_html=True)
                qc1, qc2 = st.columns(2, gap="small")
                if qc1.button("+ Run New Screening", key="dash_new", width="stretch"):
                    set_page("New Screening")
                    st.rerun()
                if qc2.button("Check High-Risk Sample", key="dash_sample", width="stretch"):
                    rec = evaluate_patient("Sample Patient", HIGH_EXAMPLE, model_name, threshold, models, basic_model, Xtr)
                    st.session_state.history.insert(0, rec)
                    save_history(st.session_state.history)
                    st.session_state.active_idx = 0
                    st.rerun()

        st.write("")
        # Card 4: Recent Screenings
        with card("dash_recent"):
            rh1, rh2 = st.columns([3, 1])
            rh1.markdown('<div class="cc-card-title">Recent Screenings</div>', unsafe_allow_html=True)
            with rh2:
                if st.button("See All", key="dash_see_all", width="stretch"):
                    set_page("History")
                    st.rerun()

            if not st.session_state.history:
                st.markdown('<div class="cc-sub" style="padding:0.75rem 0;">No patients screened in this session yet. Click <strong>New Screening</strong> above to add one.</div>', unsafe_allow_html=True)
            else:
                for idx, rec in enumerate(st.session_state.history[:3]):
                    rp = rec["patient"]
                    init = html.escape((rec["label"].strip() or "P")[0].upper())
                    rc1, rc2 = st.columns([3.7, 1.0], vertical_alignment="center")
                    with rc1:
                        st.markdown(
                            f"""<div class="cc-rec">
<div class="cc-avatar" style="background:{rec['color']};">{init}</div>
<div class="cc-rec-mid">
<div class="cc-rec-name">{html.escape(rec['label'])}</div>
<div class="cc-rec-meta">{int(rp['age'])}y {'M' if rp['sex']==1 else 'F'} &middot; BP {int(rp['trestbps'])} &middot; Chol {int(rp['chol'])} &middot; {SHORT_MODEL[rec['model']]}</div>
</div>
<div class="cc-rec-score">
<div class="cc-rec-pct" style="color:{rec['color']};">{rec['prob']:.1%}</div>
<div class="cc-rec-tier">{rec['tier']}</div>
</div>
</div>""",
                            unsafe_allow_html=True,
                        )
                    with rc2:
                        if st.button("Report", key=f"dash_rep_{idx}", width="stretch"):
                            st.session_state.active_idx = idx
                            st.session_state.show_all_factors = False
                            set_page("Report", scroll_top=True, rec_id=rec.get("id"))
                            st.rerun()

# ---------------------------------------------------------------------------
# VIEW 2: New Screening
# ---------------------------------------------------------------------------
elif st.session_state.page == "New Screening":
    left, right = st.columns([2.3, 1.0], gap="medium")
    with left:
        with card("ns_form"):
            p = st.session_state.draft
            rev = st.session_state.form_rev
            with st.form(f"screen_form_{rev}"):
                st.markdown('<div class="cc-step-first"><span class="cc-step-num">01</span><span class="cc-step-txt">Patient Profile</span><span class="cc-step-sub">Demographics & symptoms</span></div>', unsafe_allow_html=True)
                r1, r2, r3, r4 = st.columns([1.3, 0.9, 0.9, 1.3], gap="small")
                with r1:
                    name_val = st.text_input("Patient name or ID", value=st.session_state.draft_name, placeholder="e.g. Ali (optional)")
                with r2:
                    age = st.number_input("Age (years)", 20, 90, int(p["age"]))
                with r3:
                    sex = st.selectbox("Sex", [1, 0], index=0 if p["sex"] == 1 else 1, format_func=SEX_MAP.get)
                with r4:
                    cp = st.selectbox("Chest pain type", [1, 2, 3, 4], index=[1, 2, 3, 4].index(int(p["cp"])), format_func=CP_MAP.get)

                st.markdown('<div class="cc-step"><span class="cc-step-num">02</span><span class="cc-step-txt">Routine Clinic Readings</span><span class="cc-step-sub">Standard vitals & labs</span></div>', unsafe_allow_html=True)
                b1, b2, b3, b4 = st.columns(4, gap="small")
                with b1:
                    trestbps = st.number_input("Resting BP (mm Hg)", 80, 220, int(p["trestbps"]))
                with b2:
                    chol = st.number_input("Cholesterol (mg/dl)", 100, 600, int(p["chol"]))
                with b3:
                    fbs = st.selectbox("Fasting sugar > 120", [0, 1], index=int(p["fbs"]), format_func=YN_MAP.get)
                with b4:
                    restecg = st.selectbox("Resting ECG", [0, 1, 2], index=int(p["restecg"]), format_func=RESTECG_MAP.get)

                st.markdown('<div class="cc-step"><span class="cc-step-num">03</span><span class="cc-step-txt">Exercise Test & Heart Scan</span><span class="cc-step-sub">Leave defaults if unavailable</span></div>', unsafe_allow_html=True)
                e1, e2, e3 = st.columns(3, gap="small")
                with e1:
                    thalach = st.number_input("Max heart rate (bpm)", 60, 220, int(p["thalach"]))
                    exang = st.selectbox("Exercise chest pain", [0, 1], index=int(p["exang"]), format_func=YN_MAP.get)
                with e2:
                    oldpeak = st.number_input("ST depression (oldpeak)", 0.0, 6.5, float(p["oldpeak"]), 0.1, format="%.1f")
                    slope = st.selectbox("ST slope", [1, 2, 3], index=[1, 2, 3].index(int(p["slope"])), format_func=SLOPE_MAP.get)
                with e3:
                    ca = st.selectbox("Major vessels (ca)", [0, 1, 2, 3], index=int(p["ca"]))
                    thal = st.selectbox("Thalassemia scan", [3, 6, 7], index=[3, 6, 7].index(int(p["thal"])), format_func=THAL_MAP.get)

                st.markdown('<div style="border-top:1px solid #e9ebef; margin:0.45rem 0 0.35rem 0;"></div>', unsafe_allow_html=True)
                f1, f2, f3 = st.columns([1.25, 0.95, 1.4], gap="small", vertical_alignment="bottom")
                with f1:
                    chosen_model = st.selectbox("Model", list(models), index=list(models).index(model_name))
                with f2:
                    chosen_threshold = st.number_input("Alert cutoff", 0.30, 0.70, float(threshold), 0.05, format="%.2f")
                with f3:
                    submitted = st.form_submit_button("Run Screening & View Report", width="stretch")

                if submitted:
                    new_p = {
                        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
                        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
                        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
                    }
                    label = name_val.strip() or f"Patient {len(st.session_state.history) + 1}"
                    loader = st.empty()
                    loader.markdown(
                        f"""<div class="cc-loader-overlay">
<div class="cc-loader-card">
<svg width="96" height="36" viewBox="0 0 96 36" fill="none" xmlns="http://www.w3.org/2000/svg">
<polyline points="2 18 22 18 30 6 40 30 48 12 54 18 94 18" stroke="#e5e7eb" stroke-width="2.4" stroke-linecap="square" stroke-linejoin="miter"/>
<polyline class="cc-loader-ecg" points="2 18 22 18 30 6 40 30 48 12 54 18 94 18" stroke="#dc2626" stroke-width="2.6" stroke-linecap="square" stroke-linejoin="miter"/>
</svg>
<div class="cc-loader-title">Analyzing {html.escape(label)}</div>
<div class="cc-loader-sub">Running {html.escape(chosen_model)} &middot; Preparing report</div>
<div class="cc-loader-track"><div class="cc-loader-bar"></div></div>
</div>
</div>""",
                        unsafe_allow_html=True,
                    )
                    st.session_state.draft = dict(new_p)
                    st.session_state.draft_name = name_val.strip()
                    st.session_state.model_name = chosen_model
                    st.session_state.threshold = chosen_threshold
                    st.session_state.show_all_factors = False
                    rec = evaluate_patient(label, new_p, chosen_model, chosen_threshold, models, basic_model, Xtr)
                    st.session_state.history.insert(0, rec)
                    save_history(st.session_state.history)
                    st.session_state.active_idx = 0
                    time.sleep(0.85)
                    loader.empty()
                    set_page("Report", scroll_top=True, rec_id=rec.get("id"))
                    st.rerun()

    with right:
        gap_pct = (train_acc[model_name] - cv_val.loc[model_name, "accuracy"]) * 100
        g_col = "#10b981" if gap_pct < 6 else "#d97706"
        with card("ns_model"):
            st.markdown(
                f"""<div class="cc-label" style="margin-bottom:0.15rem;">Active Model</div>
<div style="font-size:1.02rem; font-weight:700; color:#111827; margin-bottom:0.35rem;">{model_name}</div>
<div class="cc-kv"><span style="color:#6b7280;">CV Accuracy</span><strong>{cv_val.loc[model_name, 'accuracy']:.1%}</strong></div>
<div class="cc-kv"><span style="color:#6b7280;">Overfit Gap</span><strong style="color:{g_col};">+{gap_pct:.1f}%</strong></div>
<div class="cc-kv"><span style="color:#6b7280;">Alert Cutoff</span><strong>{threshold:.0%}</strong></div>""",
                unsafe_allow_html=True,
            )
        with card("ns_samples"):
            st.markdown('<div class="cc-label" style="margin-bottom:0.3rem;">Sample Profiles</div>', unsafe_allow_html=True)
            sp1, sp2 = st.columns(2, gap="small")
            with sp1:
                if st.button("Low-risk", width="stretch"):
                    st.session_state.draft = dict(LOW_EXAMPLE)
                    st.session_state.draft_name = "Sample — Low"
                    st.session_state.form_rev += 1
                    st.rerun()
            with sp2:
                if st.button("High-risk", width="stretch"):
                    st.session_state.draft = dict(HIGH_EXAMPLE)
                    st.session_state.draft_name = "Sample — High"
                    st.session_state.form_rev += 1
                    st.rerun()
            if st.button("Reset defaults", width="stretch"):
                st.session_state.draft = dict(DEFAULT_PATIENT)
                st.session_state.draft_name = ""
                st.session_state.form_rev += 1
                st.rerun()
        with card("ns_cohort"):
            st.markdown(
                f"""<div class="cc-label" style="margin-bottom:0.2rem;">Cohort Averages</div>
<div class="cc-kv"><span style="color:#6b7280;">Age</span><strong>{df['age'].mean():.1f} yrs</strong></div>
<div class="cc-kv"><span style="color:#6b7280;">Resting BP</span><strong>{df['trestbps'].mean():.0f} mm Hg</strong></div>
<div class="cc-kv"><span style="color:#6b7280;">Cholesterol</span><strong>{df['chol'].mean():.0f} mg/dl</strong></div>
<div class="cc-kv"><span style="color:#6b7280;">Max Heart Rate</span><strong>{df['thalach'].mean():.0f} bpm</strong></div>""",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# VIEW 3: Report (auto-scrolls to top on submit / Open Report!)
# ---------------------------------------------------------------------------
elif st.session_state.page == "Report":
    if not st.session_state.history or st.session_state.active_idx is None:
        with card("rep_empty"):
            st.markdown('<div class="cc-card-title">No report selected</div>', unsafe_allow_html=True)
            st.markdown('<div class="cc-sub" style="margin:0.35rem 0 0.85rem 0;">Run a screening from New Screening to open a report.</div>', unsafe_allow_html=True)
            if st.button("Go to New Screening"):
                set_page("New Screening")
                st.rerun()
    else:
        rec = st.session_state.history[st.session_state.active_idx]
        p = rec["patient"]
        if rec["prob"] >= rec["threshold"]:
            expl = f"Above the {rec['threshold']:.0%} screening cutoff. Consider seeing a doctor."
        elif rec["prob"] >= max(0.0, rec["threshold"] - 0.15):
            expl = f"Slightly below the {rec['threshold']:.0%} cutoff. Monitor risk factors."
        else:
            expl = f"Well below the {rec['threshold']:.0%} screening cutoff."

        st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)

        # Clean Patient Action Bar (buttons neatly right-aligned in header, NOT in the middle)
        with card("rep_header"):
            pt_l, pt_b1, pt_b2, pt_b3 = st.columns([2.7, 0.85, 0.95, 1.05], gap="small", vertical_alignment="center")
            with pt_l:
                st.markdown(
                    f"""<div style="display:flex; align-items:center; gap:0.65rem; flex-wrap:wrap; margin-bottom:0.15rem;">
<span style="font-size:1.3rem; font-weight:800; color:#111827; letter-spacing:-0.02em;">{html.escape(rec['label'])}</span>
<span class="cc-pill-risk" style="background:{rec['soft_bg']}; color:{rec['color']};">{rec['tier']}</span>
</div>
<div class="cc-sub">{int(p['age'])} yrs &middot; {SEX_MAP[int(p['sex'])]} &middot; {CP_MAP[int(p['cp'])]} &middot; {rec['model']} &middot; Cutoff {rec['threshold']:.0%}</div>""",
                    unsafe_allow_html=True,
                )
            with pt_b1:
                if st.button("Edit Details", width="stretch"):
                    st.session_state.draft = dict(p)
                    st.session_state.draft_name = rec["label"]
                    st.session_state.form_rev += 1
                    set_page("New Screening")
                    st.rerun()
            with pt_b2:
                if st.button("New Screening", width="stretch"):
                    st.session_state.draft = dict(DEFAULT_PATIENT)
                    st.session_state.draft_name = ""
                    st.session_state.form_rev += 1
                    set_page("New Screening")
                    st.rerun()
            with pt_b3:
                st.download_button(
                    "Download PDF",
                    data=cached_pdf_report(rec.get("id", ""), json.dumps(rec, sort_keys=True)),
                    file_name=f"cardiocheck_{rec['label'].lower().replace(' ', '_')}.pdf",
                    mime="application/pdf",
                    width="stretch",
                )

        # Balanced 3-column visual row (equal height cards, breathable spacing, no duplicate %)
        c_g, c_cmp, c_vit = st.columns([1.05, 1.25, 1.0], gap="medium")
        with c_g:
            with card("rep_gauge", height=338):
                st.markdown('<div class="cc-card-title" style="margin-bottom:0.35rem;">Estimated Risk</div>', unsafe_allow_html=True)
                st.markdown(cached_gauge_img(round(rec["prob"], 4), rec["threshold"], rec["color"]), unsafe_allow_html=True)
                st.markdown(
                    f'<div class="cc-sub" style="text-align:center; color:#374151; padding:0.4rem 0 0.1rem 0; border-top:1px solid #f2f3f5;">{expl}</div>',
                    unsafe_allow_html=True,
                )
        with c_cmp:
            with card("rep_cmp", height=338):
                st.markdown('<div class="cc-card-title" style="margin-bottom:0.35rem;">Full Screening vs Basic Clinic</div>', unsafe_allow_html=True)
                st.markdown(cached_compare_img(round(rec["prob"], 4), round(rec["basic_prob"], 4), rec["threshold"], rec["color"]), unsafe_allow_html=True)
                diff = (rec["prob"] - rec["basic_prob"]) * 100
                st.markdown(
                    f'<div class="cc-sub" style="text-align:center; color:#374151; padding:0.4rem 0 0.1rem 0; border-top:1px solid #f2f3f5;">Exercise &amp; scan shifted estimate by <strong>{diff:+.1f} pp</strong>.</div>',
                    unsafe_allow_html=True,
                )
        with c_vit:
            with card("rep_vitals", height=338):
                st.markdown('<div class="cc-card-title" style="margin-bottom:0.55rem;">Readings vs Average</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""<div class="cc-vital-grid" style="margin-bottom:0.65rem;">
<div class="cc-vital-tile"><div class="cc-vital-lbl">Resting BP</div><div class="cc-vital-val">{int(p['trestbps'])}</div><div class="cc-vital-ref">mm Hg &middot; avg {df['trestbps'].mean():.0f}</div></div>
<div class="cc-vital-tile"><div class="cc-vital-lbl">Cholesterol</div><div class="cc-vital-val">{int(p['chol'])}</div><div class="cc-vital-ref">mg/dl &middot; avg {df['chol'].mean():.0f}</div></div>
<div class="cc-vital-tile"><div class="cc-vital-lbl">Max Heart Rate</div><div class="cc-vital-val">{int(p['thalach'])}</div><div class="cc-vital-ref">bpm &middot; avg {df['thalach'].mean():.0f}</div></div>
<div class="cc-vital-tile"><div class="cc-vital-lbl">ST Depression</div><div class="cc-vital-val">{float(p['oldpeak']):.1f}</div><div class="cc-vital-ref">oldpeak &middot; avg {df['oldpeak'].mean():.1f}</div></div>
</div>
<div class="cc-sub" style="text-align:center; color:#374151; padding:0.4rem 0 0.1rem 0; border-top:1px solid #f2f3f5;">Compared with Cleveland cohort averages.</div>""",
                    unsafe_allow_html=True,
                )

        # Clean Key Factors Card underneath
        with card("rep_factors"):
            fh1, fh2 = st.columns([4.0, 1.0], vertical_alignment="center")
            fh1.markdown(
                f'<div class="cc-card-title">Key Factors Behind This Score</div>'
                f'<div class="cc-sub" style="margin-top:0.12rem;">{"All 13" if st.session_state.show_all_factors else "Top 6"} inputs relative to the average training patient ({rec["unit"]}).</div>',
                unsafe_allow_html=True,
            )
            with fh2:
                if st.button("Top 6 only" if st.session_state.show_all_factors else "Show all 13", width="stretch"):
                    st.session_state.show_all_factors = not st.session_state.show_all_factors
                    st.rerun()

            shown = rec["factors"] if st.session_state.show_all_factors else rec["factors"][:6]
            up_list = [f for f in shown if f["contrib"] > 0.0005]
            dn_list = [f for f in shown if f["contrib"] < -0.0005]

            def render_bars(items, col_hex, prefix):
                if not items:
                    return '<div class="cc-sub">None in this view.</div>'
                return "".join(
                    f'<div class="cc-f-row"><div class="cc-f-top"><span><strong>{html.escape(f["label"])}</strong> <span style="color:#6b7280;">({html.escape(f["value"])})</span></span>'
                    f'<span style="color:{col_hex}; font-weight:700;">{prefix}{f["contrib"]:.3f}</span></div>'
                    f'<div class="cc-f-track"><div class="cc-f-fill" style="width:{max(3.0, f["bar_pct"]):.1f}%; background:{col_hex};"></div></div></div>'
                    for f in items
                )

            st.markdown('<div style="border-top:1px solid #f2f3f5; margin:0.55rem 0;"></div>', unsafe_allow_html=True)
            fc1, fc2 = st.columns(2, gap="large")
            with fc1:
                st.markdown('<div style="font-size:0.82rem; font-weight:700; color:#dc2626; margin-bottom:0.25rem;">Pushed risk higher</div>', unsafe_allow_html=True)
                st.markdown(render_bars(up_list, "#dc2626", "+"), unsafe_allow_html=True)
            with fc2:
                st.markdown('<div style="font-size:0.82rem; font-weight:700; color:#10b981; margin-bottom:0.25rem;">Kept risk lower</div>', unsafe_allow_html=True)
                st.markdown(render_bars(dn_list, "#10b981", ""), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# VIEW 4: History
# ---------------------------------------------------------------------------
elif st.session_state.page == "History":
    hist = st.session_state.history
    if not hist:
        with card("hist_empty"):
            st.markdown('<div class="cc-card-title">No patient history yet</div>', unsafe_allow_html=True)
            st.markdown('<div class="cc-sub" style="margin:0.35rem 0 0.85rem 0;">Screenings you run during this session will appear here.</div>', unsafe_allow_html=True)
            if st.button("+ Start New Screening"):
                set_page("New Screening")
                st.rerun()
    else:
        n_high = sum(1 for r in hist if r["tier"] == "High Risk")
        n_low = sum(1 for r in hist if r["tier"] == "Low Risk")
        avg_r = sum(r["prob"] for r in hist) / len(hist)
        st.markdown(
            f"""<div class="cc-kpi-row">
<div class="cc-kpi-card"><div class="cc-kpi-lbl">Total Checked</div><div class="cc-kpi-val">{len(hist)}</div></div>
<div class="cc-kpi-card"><div class="cc-kpi-lbl">Low Risk</div><div class="cc-kpi-val" style="color:#10b981;">{n_low}</div></div>
<div class="cc-kpi-card"><div class="cc-kpi-lbl">High Risk</div><div class="cc-kpi-val" style="color:#dc2626;">{n_high}</div></div>
<div class="cc-kpi-card"><div class="cc-kpi-lbl">Mean Risk</div><div class="cc-kpi-val">{avg_r:.1%}</div></div>
</div>""",
            unsafe_allow_html=True,
        )
        with card("hist_list"):
            hc1, hc2 = st.columns([3.5, 1])
            hc1.markdown('<div class="cc-card-title">All Screenings</div>', unsafe_allow_html=True)
            with hc2:
                if st.button("Clear all", width="stretch"):
                    st.session_state.history = []
                    save_history([])
                    st.session_state.active_idx = None
                    if "id" in st.query_params:
                        del st.query_params["id"]
                    st.rerun()
            st.markdown('<div style="border-top:1px solid #eceef2; margin:0.65rem 0 0.45rem 0;"></div>', unsafe_allow_html=True)
            for idx, rec in enumerate(hist):
                rp = rec["patient"]
                init = html.escape((rec["label"].strip() or "P")[0].upper())
                rc1, rc2 = st.columns([4.4, 1.0], vertical_alignment="center")
                with rc1:
                    st.markdown(
                        f"""<div class="cc-rec">
<div class="cc-avatar" style="background:{rec['color']};">{init}</div>
<div class="cc-rec-mid">
<div class="cc-rec-name">{html.escape(rec['label'])}</div>
<div class="cc-rec-meta">{int(rp['age'])}y {'M' if rp['sex']==1 else 'F'} &middot; BP {int(rp['trestbps'])} &middot; Chol {int(rp['chol'])} &middot; HR {int(rp['thalach'])} &middot; {rec['model']}</div>
</div>
<div class="cc-rec-score">
<div class="cc-rec-pct" style="color:{rec['color']};">{rec['prob']:.1%}</div>
<div class="cc-rec-tier">{rec['tier']}</div>
</div>
</div>""",
                        unsafe_allow_html=True,
                    )
                with rc2:
                    if st.button("Report", key=f"hist_rep_{idx}", width="stretch"):
                        st.session_state.active_idx = idx
                        st.session_state.show_all_factors = False
                        set_page("Report", scroll_top=True, rec_id=rec.get("id"))
                        st.rerun()
                if idx < len(hist) - 1:
                    st.markdown('<div style="border-top:1px solid #f2f3f5; margin:0.35rem 0;"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# VIEW 5: Models (fits cleanly on 1 viewport with crisp header & card gaps!)
# ---------------------------------------------------------------------------
elif st.session_state.page == "Models":
    st.markdown('<div style="height:1.25rem;"></div>', unsafe_allow_html=True)

    best_m = min(cv_val.index, key=lambda name: train_acc[name] - cv_val.loc[name, "accuracy"])
    best_gap = (train_acc[best_m] - cv_val.loc[best_m, "accuracy"]) * 100
    mc = st.columns(3, gap="medium")
    for col, n in zip(mc, cv_val.index):
        gap = (train_acc[n] - cv_val.loc[n, "accuracy"]) * 100
        te_acc = metrics(yte, models[n].predict_proba(Xte)[:, 1] >= threshold)[0]
        is_best = n == best_m
        tag = '<span class="cc-pill-risk" style="background:#fef2f2; color:#dc2626; font-size:0.68rem; padding:0.18rem 0.5rem;">Best fit</span>' if is_best else ""
        g_col = "#10b981" if gap < 6 else "#dc2626"
        col.markdown(
            f"""<div class="cc-m-card{' cc-m-best' if is_best else ''}" style="padding:0.8rem 1.05rem;">
<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.45rem;">
<span style="font-size:0.96rem; font-weight:700; color:#111827;">{n}</span>{tag}
</div>
<div style="display:flex; justify-content:space-between; font-size:0.82rem; color:#6b7280;">
<span>CV <strong style="color:#111827;">{cv_val.loc[n, 'accuracy']:.1%}</strong></span>
<span>Test <strong style="color:#111827;">{te_acc:.1%}</strong></span>
<span>Gap <strong style="color:{g_col};">+{gap:.1f}%</strong></span>
</div>
</div>""",
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:0.95rem;"></div>', unsafe_allow_html=True)
    with card("models_eval"):
        sc1, sc2, k1, k2, k3, k4 = st.columns([1.45, 0.9, 0.72, 0.72, 0.72, 0.72], gap="small", vertical_alignment="bottom")
        with sc1:
            sel_m = st.selectbox("Evaluate model", list(models), index=list(models).index(model_name), key="acc_sel")
        with sc2:
            sel_t = st.number_input("Alert cutoff", 0.30, 0.70, float(threshold), 0.05, format="%.2f", key="acc_thr")
        if sel_m != model_name or abs(sel_t - threshold) > 1e-9:
            st.session_state.model_name = sel_m
            st.session_state.threshold = sel_t
            model_name, threshold = sel_m, sel_t

        pred_te = models[model_name].predict_proba(Xte)[:, 1] >= threshold
        acc, prec, rec_score, f1 = metrics(yte, pred_te)
        for kcol, klbl, kval in [(k1, "Accuracy", acc), (k2, "Precision", prec), (k3, "Recall", rec_score), (k4, "F1-score", f1)]:
            kcol.markdown(
                f'<div style="background:#f8f9fb; border:1px solid #e9ebef; padding:0.34rem 0.55rem; text-align:center;">'
                f'<div style="font-size:0.66rem; color:#6b7280; font-weight:600; text-transform:uppercase;">{klbl}</div>'
                f'<div style="font-size:1.05rem; color:#111827; font-weight:800; font-variant-numeric:tabular-nums;">{kval:.1%}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div style="border-top:1px solid #f0f2f5; margin:0.65rem 0 0.55rem 0;"></div>', unsafe_allow_html=True)

        g1, g2, g3 = st.columns([0.95, 1.15, 1.25], gap="medium", vertical_alignment="top")
        with g1:
            st.markdown('<div style="font-size:0.86rem; font-weight:700; color:#111827; margin-bottom:0.25rem;">Confusion Matrix (61 test)</div>', unsafe_allow_html=True)
            st.markdown(cached_cm_img(model_name, threshold), unsafe_allow_html=True)
        with g2:
            st.markdown('<div style="font-size:0.86rem; font-weight:700; color:#111827; margin-bottom:0.25rem;">Training vs 5-Fold CV</div>', unsafe_allow_html=True)
            st.markdown(cached_cv_img(), unsafe_allow_html=True)
        with g3:
            st.markdown('<div style="font-size:0.86rem; font-weight:700; color:#111827; margin-bottom:0.25rem;">5-Fold CV Summary (n = 242)</div>', unsafe_allow_html=True)
            rows_html = []
            for n in cv_val.index:
                hi = ' class="cc-hi"' if n == model_name else ""
                gap = (train_acc[n] - cv_val.loc[n, "accuracy"]) * 100
                g_col = "#10b981" if gap < 6 else "#dc2626"
                rows_html.append(
                    f'<tr{hi}><td>{SHORT_MODEL[n]}</td><td class="cc-num">{cv_val.loc[n, "accuracy"]:.1%}</td>'
                    f'<td class="cc-num">{cv_val.loc[n, "precision"]:.1%}</td>'
                    f'<td class="cc-num">{cv_val.loc[n, "recall"]:.1%}</td>'
                    f'<td class="cc-num">{cv_val.loc[n, "f1"]:.1%}</td>'
                    f'<td class="cc-num" style="color:{g_col}; font-weight:700;">+{gap:.1f}%</td></tr>'
                )
            st.markdown(
                f"""<table class="cc-table" style="font-size:0.8rem;">
<thead><tr><th>Model</th><th class="cc-num">Acc</th><th class="cc-num">Prec</th><th class="cc-num">Rec</th><th class="cc-num">F1</th><th class="cc-num">Gap</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody>
</table>
<div class="cc-sub" style="margin-top:0.55rem; font-size:0.78rem; line-height:1.45;"><strong>{best_m}</strong> has the smallest train–val gap (+{best_gap:.1f}%), making it the most reliable choice on unseen patients.</div>""",
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    """<div class="cc-footer">
<span>CardioCheck &middot; This tool is for education only and is not a medical diagnosis.</span>
<span>Cleveland Heart Disease Dataset (n = 303 &middot; 164 healthy, 139 disease)</span>
</div>""",
    unsafe_allow_html=True,
)
