# AI-Powered Fraud Detection and Financial Transaction Risk Analysis System Using Machine Learning
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
import hashlib
import warnings

warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud AI", layout="wide", initial_sidebar_state="collapsed"
)

# ─── SESSION STATE INIT ───────────────────────────────────────────────────────
if "page" not in st.session_state:
    st.session_state.page = "landing"
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "users_db" not in st.session_state:
    st.session_state.users_db = {}
if "active_nav" not in st.session_state:
    st.session_state.active_nav = "Dashboard"
if "reg_success" not in st.session_state:
    st.session_state.reg_success = False


def hash_pw(pw):
    return hashlib.sha256(pw.encode()).hexdigest()


def go_to(page):
    st.session_state.page = page


# ─── GLOBAL CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=IM+Fell+English:ital@0;1&display=swap');

*, html, body, [class*="css"] {
    font-family: 'Times New Roman', Times, serif !important;
    box-sizing: border-box;
}
.main { background: #F5F0E8; }
.block-container { padding: 0 !important; max-width: 100% !important; }

#MainMenu, footer, header { visibility: hidden; }
[data-testid="stSidebar"] { display: none; }
[data-testid="collapsedControl"] { display: none; }
section[data-testid="stSidebarContent"] { display: none; }

/* ─── LANDING PAGE ─── */
.lp-root {
    min-height: 100vh;
    background: #0D1117;
    display: flex;
    flex-direction: column;
}
.lp-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1.4rem 3rem;
    border-bottom: 1px solid rgba(255,255,255,0.08);
}
.lp-logo {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.45rem;
    font-weight: bold;
    color: #FFFFFF;
    letter-spacing: 0.02em;
}
.lp-logo span { color: #5B9BD5; }
.lp-nav-btns { display: flex; gap: 0.8rem; }
.lp-btn-ghost {
    background: transparent;
    border: 1.5px solid rgba(255,255,255,0.3);
    color: #FFFFFF;
    padding: 0.45rem 1.4rem;
    border-radius: 4px;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.95rem;
    cursor: pointer;
    text-decoration: none;
    transition: all 0.2s;
}
.lp-btn-ghost:hover { border-color: #5B9BD5; color: #5B9BD5; }
.lp-btn-solid {
    background: #5B9BD5;
    border: 1.5px solid #5B9BD5;
    color: #FFFFFF;
    padding: 0.45rem 1.4rem;
    border-radius: 4px;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.95rem;
    font-weight: bold;
    cursor: pointer;
    text-decoration: none;
}
.lp-hero {
    flex: 1;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 5rem 2rem 3rem;
    text-align: center;
}
.lp-badge {
    display: inline-block;
    background: rgba(91,155,213,0.15);
    border: 1px solid rgba(91,155,213,0.4);
    color: #8DBDE8;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.82rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    padding: 0.3rem 1rem;
    border-radius: 2px;
    margin-bottom: 2rem;
}
.lp-h1 {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: clamp(2.4rem, 5vw, 3.8rem);
    font-weight: bold;
    color: #FFFFFF;
    line-height: 1.15;
    letter-spacing: -0.01em;
    margin-bottom: 1.3rem;
    max-width: 820px;
}
.lp-h1 span { color: #5B9BD5; }
.lp-sub {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.1rem;
    color: #8A93A8;
    max-width: 560px;
    line-height: 1.75;
    margin-bottom: 2.8rem;
}
.lp-cta-row { display: flex; gap: 1rem; justify-content: center; margin-bottom: 4rem; }
.lp-cta-primary {
    background: #5B9BD5;
    color: #FFFFFF;
    padding: 0.75rem 2.4rem;
    border-radius: 4px;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1rem;
    font-weight: bold;
    border: none;
    cursor: pointer;
}
.lp-cta-secondary {
    background: rgba(255,255,255,0.07);
    color: #FFFFFF;
    padding: 0.75rem 2.4rem;
    border-radius: 4px;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1rem;
    border: 1.5px solid rgba(255,255,255,0.18);
    cursor: pointer;
}
.lp-stats {
    display: flex;
    gap: 3rem;
    justify-content: center;
    border-top: 1px solid rgba(255,255,255,0.08);
    padding-top: 2.5rem;
}
.lp-stat-val {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 2.1rem;
    font-weight: bold;
    color: #FFFFFF;
}
.lp-stat-lbl { font-size: 0.82rem; color: #8A93A8; margin-top: 0.25rem; }
.lp-features {
    background: #10161F;
    border-top: 1px solid rgba(255,255,255,0.07);
    padding: 3.5rem 3rem;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1.5rem;
}
.lp-feat-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 6px;
    padding: 1.5rem 1.6rem;
}
.lp-feat-title {
    font-family: 'Times New Roman', Times, serif !important;
    font-weight: bold;
    color: #FFFFFF;
    margin-bottom: 0.5rem;
    font-size: 1rem;
}
.lp-feat-desc  {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.88rem;
    color: #8A93A8;
    line-height: 1.65;
}
.lp-feat-dot   { width: 8px; height: 8px; background: #5B9BD5; border-radius: 50%; margin-bottom: 0.9rem; }

/* ─── AUTH PAGES ─── */
.auth-root {
    min-height: 100vh;
    background: linear-gradient(135deg, #0D1117 0%, #131B24 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 2rem;
}
.auth-card {
    background: #FFFFFF;
    border-radius: 8px;
    padding: 2.6rem 3rem;
    width: 100%;
    max-width: 430px;
    box-shadow: 0 20px 50px rgba(0,0,0,0.45);
}
.auth-logo {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.2rem;
    font-weight: bold;
    color: #111827;
    margin-bottom: 0.3rem;
}
.auth-logo span { color: #5B9BD5; }
.auth-title {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.5rem;
    font-weight: bold;
    color: #111827;
    margin-bottom: 0.3rem;
    margin-top: 1.4rem;
}
.auth-sub   {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.9rem;
    color: #6B7280;
    margin-bottom: 1.8rem;
}
.auth-label {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.85rem;
    font-weight: bold;
    color: #374151;
    margin-bottom: 0.3rem;
    display: block;
}
.auth-link  { color: #5B9BD5; cursor: pointer; font-weight: bold; text-decoration: none; }
.auth-link:hover { text-decoration: underline; }
.auth-divider {
    font-family: 'Times New Roman', Times, serif !important;
    text-align: center;
    color: #9CA3AF;
    font-size: 0.88rem;
    margin: 1.2rem 0;
}
.auth-back  { color: #6B7280; font-size: 0.85rem; cursor: pointer; }
.auth-back:hover { color: #5B9BD5; }
.auth-success {
    background: #ECFDF5; border: 1px solid #6EE7B7;
    border-radius: 6px; padding: 0.9rem 1rem;
    color: #065F46; font-size: 0.9rem; font-weight: bold;
    margin-bottom: 1rem;
}
.auth-error {
    background: #FEF2F2; border: 1px solid #FCA5A5;
    border-radius: 6px; padding: 0.9rem 1rem;
    color: #991B1B; font-size: 0.9rem; font-weight: bold;
    margin-bottom: 1rem;
}

/* ─── APP LAYOUT ─── */
.app-shell {
    display: flex;
    min-height: 100vh;
    background: #F5F0E8;
}
.app-sidebar {
    width: 248px;
    min-height: 100vh;
    background: #0D1117;
    position: fixed;
    left: 0; top: 0;
    display: flex;
    flex-direction: column;
    z-index: 100;
    border-right: 1px solid rgba(255,255,255,0.07);
}
.sb-logo {
    padding: 1.6rem 1.5rem 1rem;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.15rem;
    font-weight: bold;
    color: #FFFFFF;
    border-bottom: 1px solid rgba(255,255,255,0.07);
    margin-bottom: 0.6rem;
}
.sb-logo span { color: #5B9BD5; }
.sb-user {
    padding: 0.7rem 1.5rem 0.9rem;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.82rem;
    color: #5A6478;
    border-bottom: 1px solid rgba(255,255,255,0.07);
    margin-bottom: 0.8rem;
}
.sb-user b { color: #A0ABBE; }
.sb-nav-label {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #3E4860;
    padding: 0 1.5rem;
    margin-bottom: 0.3rem;
    margin-top: 0.5rem;
}
.sb-item {
    display: flex;
    align-items: center;
    gap: 0.7rem;
    padding: 0.65rem 1.5rem;
    color: #7A8499;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.92rem;
    cursor: pointer;
    border-left: 3px solid transparent;
    transition: all 0.15s;
    text-decoration: none;
    margin: 0.05rem 0;
}
.sb-item:hover  { background: rgba(91,155,213,0.09); color: #FFFFFF; }
.sb-item.active { background: rgba(91,155,213,0.14); color: #FFFFFF; border-left-color: #5B9BD5; }
.sb-dot { width: 6px; height: 6px; background: currentColor; border-radius: 50%; opacity: 0.6; flex-shrink: 0; }
.sb-bottom {
    margin-top: auto;
    padding: 1rem 1.5rem;
    border-top: 1px solid rgba(255,255,255,0.07);
}
.sb-logout {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.88rem;
    color: #5A6478;
    cursor: pointer;
    padding: 0.4rem 0;
}
.sb-logout:hover { color: #EF4444; }

/* ─── CONTENT AREA ─── */
.app-content {
    margin-left: 248px;
    flex: 1;
    min-height: 100vh;
    background: #F5F0E8;
}
.app-topbar {
    background: #FFFFFF;
    border-bottom: 1px solid #E0D8CC;
    padding: 1rem 2.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: sticky;
    top: 0;
    z-index: 50;
}
.topbar-title {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.15rem;
    font-weight: bold;
    color: #1a1a2e;
}
.topbar-badge {
    background: #EFF6FF;
    color: #2563EB;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.8rem;
    font-weight: bold;
    padding: 0.22rem 0.8rem;
    border-radius: 2px;
    border: 1px solid #BFDBFE;
    letter-spacing: 0.04em;
}
.app-body { padding: 2rem 2.2rem 3rem; }

/* ─── KPI CARDS ─── */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 1.1rem; margin-bottom: 1.8rem; }
.kpi-card {
    background: #FFFFFF;
    border-radius: 6px;
    padding: 1.25rem 1.4rem;
    border-top: 4px solid #5B9BD5;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
}
.kpi-card.red    { border-top-color: #DC2626; }
.kpi-card.green  { border-top-color: #16A34A; }
.kpi-card.amber  { border-top-color: #B45309; }
.kpi-card.violet { border-top-color: #7C3AED; }
.kpi-card.teal   { border-top-color: #0D9488; }
.kpi-lbl {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: #9CA3AF;
    margin-bottom: 0.4rem;
}
.kpi-val {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.75rem;
    font-weight: bold;
    color: #111827;
    line-height: 1.1;
}
.kpi-sub {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.78rem;
    color: #9CA3AF;
    margin-top: 0.25rem;
}

/* ─── SECTION HEADS ─── */
.sec-head {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.95rem;
    font-weight: bold;
    color: #1a1a2e;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin: 2rem 0 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #D4C9B5;
}

/* ─── CHART WRAPPER ─── */
.chart-card {
    background: #FFFFFF;
    border-radius: 6px;
    padding: 1.5rem 1.5rem 1rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    margin-bottom: 1.2rem;
}
.chart-title {
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 0.95rem;
    font-weight: bold;
    color: #374151;
    margin-bottom: 0.8rem;
}

/* ─── RESULT BOXES ─── */
.res-fraud {
    background: #FEF2F2; border: 2px solid #DC2626;
    border-radius: 6px; padding: 1.1rem 1.5rem;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.05rem; font-weight: bold; color: #991B1B;
    margin-top: 1.1rem;
}
.res-legit {
    background: #F0FDF4; border: 2px solid #16A34A;
    border-radius: 6px; padding: 1.1rem 1.5rem;
    font-family: 'Times New Roman', Times, serif !important;
    font-size: 1.05rem; font-weight: bold; color: #15803D;
    margin-top: 1.1rem;
}

/* ─── TABLES ─── */
[data-testid="stDataFrame"] { border-radius: 6px; overflow: hidden; }

/* ─── FORM INPUTS in app ─── */
.stTextInput > div > div { border-radius: 4px; border-color: #D1D5DB; }
.stNumberInput > div > div { border-radius: 4px; }
.stSelectbox > div { border-radius: 4px; }
.stSlider { padding: 0.5rem 0; }

/* Buttons in app */
.stButton > button {
    background: #5B9BD5 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 4px !important;
    font-family: 'Times New Roman', Times, serif !important;
    font-weight: bold !important;
    font-size: 0.95rem !important;
    padding: 0.55rem 1.6rem !important;
}
.stButton > button:hover { background: #4A87C0 !important; }

/* Download button */
.stDownloadButton > button {
    background: #F9FAFB !important;
    color: #374151 !important;
    border: 1.5px solid #D1D5DB !important;
    border-radius: 4px !important;
    font-family: 'Times New Roman', Times, serif !important;
    font-weight: bold !important;
    font-size: 0.9rem !important;
}

/* Tabs */
[data-baseweb="tab"] {
    font-family: 'Times New Roman', Times, serif !important;
    font-weight: bold;
    font-size: 0.95rem;
}
[aria-selected="true"] { color: #2563EB !important; border-bottom-color: #2563EB !important; font-weight: bold !important; }

/* locked page overlay */
.locked-banner {
    background: #FFFBEB;
    border: 2px solid #FCD34D;
    border-radius: 8px;
    padding: 1.8rem 2.2rem;
    text-align: center;
    margin: 2rem 0;
}
.locked-banner h3 {
    font-family: 'Times New Roman', Times, serif !important;
    color: #92400E; font-size: 1.2rem; margin-bottom: 0.5rem;
}
.locked-banner p  {
    font-family: 'Times New Roman', Times, serif !important;
    color: #78350F; font-size: 0.92rem; margin: 0;
}
</style>
""",
    unsafe_allow_html=True,
)


# ─── DATA & MODELS ────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv("fraud_detection_9400.csv")
    df["Transaction_Date"] = pd.to_datetime(df["Transaction_Date"])
    df["Risk_Tier"] = pd.cut(
        df["Risk_Score"],
        bins=[0, 33, 66, 100],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    )
    return df


@st.cache_resource
def train_models(df):
    feats = [
        "Transaction_Amount",
        "Account_Balance",
        "Customer_Income",
        "Average_Monthly_Spending",
        "Transaction_Frequency",
        "Risk_Score",
        "Customer_Age",
    ]
    X = df[feats]
    y = df["Fraudulent"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    return (
        {
            "Logistic Regression": LogisticRegression(
                max_iter=500, random_state=42
            ).fit(Xtr, ytr),
            "Decision Tree": DecisionTreeClassifier(random_state=42).fit(Xtr, ytr),
            "Random Forest": RandomForestClassifier(
                n_estimators=100, random_state=42
            ).fit(Xtr, ytr),
        },
        Xte,
        yte,
    )


@st.cache_resource
def run_kmeans(df):
    feats = [
        "Customer_Income",
        "Average_Monthly_Spending",
        "Transaction_Amount",
        "Transaction_Frequency",
    ]
    X = df[feats].copy()
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    km = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Xs)
    order = np.argsort(km.cluster_centers_[:, 0])
    lmap = {order[0]: "Low Risk", order[1]: "Medium Risk", order[2]: "High Risk"}
    result = X.copy()
    result["Cluster_raw"] = km.labels_
    result["Segment"] = result["Cluster_raw"].map(lmap)
    return result


df = load_data()
models, X_test, y_test = train_models(df)

# ─── CHART HELPERS ────────────────────────────────────────────────────────────
C_BG = "#FFFFFF"
C_GRID = "#F3F4F6"
C_TICK = "#374151"
C_TITLE = "#111827"
C_FONT = "Times New Roman"
BLUE = "#5B9BD5"
GREEN = "#16A34A"
RED = "#DC2626"
AMBER = "#B45309"
VIOLET = "#7C3AED"
TEAL = "#0D9488"
PAL = [BLUE, GREEN, RED, AMBER, VIOLET, TEAL]


def blayout(fig, title="", h=420):
    fig.update_layout(
        paper_bgcolor=C_BG,
        plot_bgcolor=C_BG,
        height=h,
        font=dict(family=C_FONT, size=13, color=C_TICK),
        title=dict(
            text=f"<b>{title}</b>",
            font=dict(size=14, color=C_TITLE, family=C_FONT),
            x=0,
            xanchor="left",
            pad=dict(b=12),
        ),
        margin=dict(l=60, r=30, t=55, b=80),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=C_TICK, size=12, family=C_FONT),
            bordercolor="#E5E7EB",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(
        gridcolor=C_GRID,
        linecolor="#E5E7EB",
        tickfont=dict(color=C_TICK, size=12, family=C_FONT),
        title_font=dict(color=C_TICK, size=13, family=C_FONT),
        title_standoff=18,
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=C_GRID,
        linecolor="#E5E7EB",
        tickfont=dict(color=C_TICK, size=12, family=C_FONT),
        title_font=dict(color=C_TICK, size=13, family=C_FONT),
        title_standoff=12,
        automargin=True,
    )
    return fig


BTS = dict(
    textfont=dict(color="#111827", size=11, family=C_FONT),
    textposition="outside",
    cliponaxis=False,
)


def kpi_html(label, value, sub="", cls=""):
    return f"<div class='kpi-card {cls}'><div class='kpi-lbl'>{label}</div><div class='kpi-val'>{value}</div><div class='kpi-sub'>{sub}</div></div>"


def chart_wrap(title, content_fn):
    st.markdown(
        f"<div class='chart-card'><div class='chart-title'>{title}</div>",
        unsafe_allow_html=True,
    )
    content_fn()
    st.markdown("</div>", unsafe_allow_html=True)


# ─── SIDEBAR RENDERER ─────────────────────────────────────────────────────────
NAV_ITEMS = [
    ("Dashboard", "Overview & KPIs"),
    ("Fraud Detection", "Prediction & Models"),
    ("Customer Segments", "K-Means Clustering"),
    ("Trend Forecast", "Fraud Forecasting"),
    ("Financial Analytics", "Business Intelligence"),
    ("Report", "Downloads & Tables"),
]

LOCKED = [
    "Fraud Detection",
    "Customer Segments",
    "Trend Forecast",
    "Financial Analytics",
]


def render_sidebar():
    with st.sidebar:
        st.markdown(
            "<div class='sb-logo'>Fraud<span>Shield</span> AI</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div class='sb-user'>Signed in as<br><b>{st.session_state.username}</b></div>",
            unsafe_allow_html=True,
        )
        for name, desc in NAV_ITEMS:
            active_cls = "active" if st.session_state.active_nav == name else ""
            lock_icon = (
                " 🔒" if (name in LOCKED and not st.session_state.logged_in) else ""
            )
            if st.button(
                f"{name}{lock_icon}",
                key=f"nav_{name}",
                use_container_width=True,
                type="secondary",
            ):
                st.session_state.active_nav = name
                st.rerun()
        st.markdown("---")
        if st.button("Logout", key="logout_btn"):
            st.session_state.logged_in = False
            st.session_state.username = ""
            st.session_state.page = "landing"
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# LANDING PAGE
# ═══════════════════════════════════════════════════════════════════════════════
def page_landing():
    st.markdown(
        """
    <div class='lp-root'>
      <nav class='lp-nav'>
        <div class='lp-logo'>Fraud<span>Shield</span> AI</div>
      </nav>
      <div class='lp-hero'>
        <div class='lp-badge'>Machine Learning — Financial Security</div>
        <h1 class='lp-h1'>Fraud Detection.<br><span>Financial Transaction Risk Analysis.</span></h1>
        <p class='lp-sub'>An end-to-end AI platform that analyses every transaction, scores risk, segments customers, and forecasts fraud trends — before losses occur.</p>
      </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown(
        "<div style='display:flex;gap:1rem;justify-content:center;margin-top:-16rem;position:relative;z-index:10'>",
        unsafe_allow_html=True,
    )
    col_l, col_c1, col_c2, col_r = st.columns([3, 1, 1, 3])
    with col_c1:
        if st.button("Get Started", key="lp_register"):
            go_to("register")
            st.rerun()
    with col_c2:
        if st.button("Sign In", key="lp_login"):
            go_to("login")
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        """
    <div style='background:#0D1117;padding:3rem 3rem 1.5rem;margin-top:-2rem'>
      <div style='display:flex;gap:3rem;justify-content:center;border-top:1px solid rgba(255,255,255,0.07);
                  padding-top:2.5rem;margin-bottom:2.5rem'>
        <div style='text-align:center'>
          <div class='lp-stat-val'>9,400</div>
          <div class='lp-stat-lbl'>Transactions Analysed</div>
        </div>
        <div style='text-align:center'>
          <div class='lp-stat-val'>7.18%</div>
          <div class='lp-stat-lbl'>Fraud Detection Rate</div>
        </div>
        <div style='text-align:center'>
          <div class='lp-stat-val'>3</div>
          <div class='lp-stat-lbl'>ML Classifiers</div>
        </div>
        <div style='text-align:center'>
          <div class='lp-stat-val'>95%+</div>
          <div class='lp-stat-lbl'>Model Accuracy</div>
        </div>
      </div>
      <div class='lp-features'>
        <div class='lp-feat-card'>
          <div class='lp-feat-dot'></div>
          <div class='lp-feat-title'>Real-Time Fraud Prediction</div>
          <div class='lp-feat-desc'>Submit transaction parameters and get instant fraud classification with probability score from three independent ML models.</div>
        </div>
        <div class='lp-feat-card'>
          <div class='lp-feat-dot'></div>
          <div class='lp-feat-title'>Customer Risk Segmentation</div>
          <div class='lp-feat-desc'>K-Means clustering automatically groups customers into Low, Medium, and High risk segments based on spending behaviour.</div>
        </div>
        <div class='lp-feat-card'>
          <div class='lp-feat-dot'></div>
          <div class='lp-feat-title'>Fraud Trend Forecasting</div>
          <div class='lp-feat-desc'>Linear regression models project fraud volume, rate, and transaction amounts up to 12 months ahead from historical patterns.</div>
        </div>
        <div class='lp-feat-card'>
          <div class='lp-feat-dot'></div>
          <div class='lp-feat-title'>Interactive Dashboard</div>
          <div class='lp-feat-desc'>Live charts across payment methods, merchant categories, device types, and risk tiers — all with clear labelled visuals.</div>
        </div>
        <div class='lp-feat-card'>
          <div class='lp-feat-dot'></div>
          <div class='lp-feat-title'>Financial Analytics</div>
          <div class='lp-feat-desc'>Drill into merchant fraud rates, top spending customers, transaction type analysis, and gender-wise risk breakdowns.</div>
        </div>
        <div class='lp-feat-card'>
          <div class='lp-feat-dot'></div>
          <div class='lp-feat-title'>Downloadable Reports</div>
          <div class='lp-feat-desc'>Export fraud predictions, cluster results, forecast tables, and full dataset as CSV files from the Report module.</div>
        </div>
      </div>
    </div>
    """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# REGISTER PAGE
# ═══════════════════════════════════════════════════════════════════════════════
def page_register():
    st.markdown("<div class='auth-root'>", unsafe_allow_html=True)
    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        st.markdown(
            """
        <div class='auth-card'>
          <div class='auth-logo'>Fraud<span>Shield</span> AI</div>
          <div class='auth-title'>Create your account</div>
          <div class='auth-sub'>Start detecting fraud with AI-powered intelligence</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        if st.session_state.get("reg_success"):
            st.success("Account created! Redirecting to login...")
            st.session_state.reg_success = False
            import time

            time.sleep(1)
            go_to("login")
            st.rerun()

        with st.form("reg_form"):
            username = st.text_input("Username", placeholder="e.g. john_doe")
            email = st.text_input("Email", placeholder="you@example.com")
            pw = st.text_input(
                "Password", type="password", placeholder="Min 6 characters"
            )
            pw2 = st.text_input(
                "Confirm Password", type="password", placeholder="Repeat password"
            )
            submit = st.form_submit_button("Create Account", use_container_width=True)

        if submit:
            if not username or not email or not pw:
                st.error("All fields are required.")
            elif len(pw) < 6:
                st.error("Password must be at least 6 characters.")
            elif pw != pw2:
                st.error("Passwords do not match.")
            elif username in st.session_state.users_db:
                st.error("Username already exists. Please choose another.")
            else:
                st.session_state.users_db[username] = {
                    "email": email,
                    "pw": hash_pw(pw),
                }
                st.session_state.reg_success = True
                st.rerun()

        st.markdown(
            "<div class='auth-divider'>Already have an account?</div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "Sign in instead", key="go_login_from_reg", use_container_width=True
        ):
            go_to("login")
            st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Back to Home", key="back_home_reg"):
            go_to("landing")
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# LOGIN PAGE
# ═══════════════════════════════════════════════════════════════════════════════
def page_login():
    st.markdown("<div class='auth-root'>", unsafe_allow_html=True)
    _, col, _ = st.columns([1, 1.2, 1])
    with col:
        st.markdown(
            """
        <div class='auth-card'>
          <div class='auth-logo'>Fraud<span>Shield</span> AI</div>
          <div class='auth-title'>Welcome back</div>
          <div class='auth-sub'>Sign in to access the full analytics platform</div>
        </div>
        """,
            unsafe_allow_html=True,
        )

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Your username")
            pw = st.text_input("Password", type="password", placeholder="Your password")
            submit = st.form_submit_button("Sign In", use_container_width=True)

        if submit:
            db = st.session_state.users_db
            if username in db and db[username]["pw"] == hash_pw(pw):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.page = "app"
                st.session_state.active_nav = "Dashboard"
                st.rerun()
            else:
                if username not in db:
                    st.error("Username not found. Please register first.")
                else:
                    st.error("Incorrect password. Please try again.")

        st.markdown(
            "<div class='auth-divider'>New to FraudShield?</div>",
            unsafe_allow_html=True,
        )
        if st.button(
            "Create an account", key="go_reg_from_login", use_container_width=True
        ):
            go_to("register")
            st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Back to Home", key="back_home_login"):
            go_to("landing")
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# APP PAGES
# ═══════════════════════════════════════════════════════════════════════════════
def topbar(title, badge=""):
    st.markdown(
        f"""
    <div class='app-topbar'>
      <div class='topbar-title'>{title}</div>
      {"<div class='topbar-badge'>"+badge+"</div>" if badge else ""}
    </div>""",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='app-body'>", unsafe_allow_html=True)


def locked_page(name):
    topbar(name)
    st.markdown(
        f"""
    <div class='locked-banner'>
      <h3>🔒 Login Required</h3>
      <p>Please sign in to access the <b>{name}</b> module.</p>
    </div>""",
        unsafe_allow_html=True,
    )
    col1, col2, _ = st.columns([1, 1, 3])
    with col1:
        if st.button("Sign In"):
            go_to("login")
            st.rerun()
    with col2:
        if st.button("Register"):
            go_to("register")
            st.rerun()
    st.markdown("</div>", unsafe_allow_html=True)


# ─── DASHBOARD ───────────────────────────────────────────────────────────────
def page_dashboard():
    topbar("Dashboard", "System Overview")

    total = len(df)
    fraud_n = int(df["Fraudulent"].sum())
    legit_n = total - fraud_n
    fraud_r = df["Fraudulent"].mean() * 100
    avg_rs = df["Risk_Score"].mean()
    avg_amt = df["Transaction_Amount"].mean()

    kpis_html = f"""
    <div class='kpi-grid'>
      {kpi_html("Total Transactions", f"{total:,}", "all records", "")}
      {kpi_html("Fraud Cases", f"{fraud_n:,}", f"{fraud_r:.2f}% of total", "red")}
      {kpi_html("Legitimate", f"{legit_n:,}", f"{100-fraud_r:.2f}% of total", "green")}
      {kpi_html("Fraud Rate", f"{fraud_r:.2f}%", "across dataset", "amber")}
      {kpi_html("Avg Risk Score", f"{avg_rs:.1f}", "out of 100", "violet")}
      {kpi_html("Avg Txn Amount", f"Rs.{avg_amt:,.0f}", "per transaction", "teal")}
    </div>"""
    st.markdown(kpis_html, unsafe_allow_html=True)

    st.markdown(
        "<div class='sec-head'>Fraud Distribution</div>", unsafe_allow_html=True
    )
    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure(
            go.Pie(
                labels=["Legitimate", "Fraudulent"],
                values=[legit_n, fraud_n],
                hole=0.50,
                marker=dict(colors=[GREEN, RED], line=dict(color="#FFFFFF", width=2.5)),
                textfont=dict(color="#111827", size=14, family=C_FONT),
                textinfo="label+percent",
                pull=[0, 0.04],
            )
        )
        blayout(fig, "Transaction Outcome Split", 400)
        fig.update_layout(
            legend=dict(
                orientation="h", yanchor="bottom", y=-0.15, xanchor="center", x=0.5
            )
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fd = df.groupby("Fraudulent")["Transaction_Amount"].mean().reset_index()
        fd["Label"] = fd["Fraudulent"].map({0: "Legitimate", 1: "Fraudulent"})
        fig = px.bar(
            fd,
            x="Label",
            y="Transaction_Amount",
            color="Label",
            color_discrete_map={"Legitimate": GREEN, "Fraudulent": RED},
            text="Transaction_Amount",
            labels={
                "Transaction_Amount": "Average Amount (Rs.)",
                "Label": "Transaction Type",
            },
        )
        fig.update_traces(texttemplate="Rs.%{text:,.0f}", **BTS, width=0.45)
        blayout(fig, "Average Transaction Amount: Fraud vs Legitimate", 400)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "<div class='sec-head'>Amount Distribution & Monthly Fraud Trend</div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        fig = px.histogram(
            df,
            x="Transaction_Amount",
            nbins=30,
            color="Fraudulent",
            color_discrete_map={0: BLUE, 1: RED},
            barmode="overlay",
            opacity=0.75,
            labels={
                "Transaction_Amount": "Amount (Rs.)",
                "count": "Number of Transactions",
                "Fraudulent": "Type",
            },
        )
        fig.for_each_trace(
            lambda t: t.update(name="Legitimate" if t.name == "0" else "Fraudulent")
        )
        blayout(fig, "Transaction Amount Distribution by Type", 400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        monthly = (
            df.groupby(df["Transaction_Date"].dt.to_period("M"))
            .agg(Total=("Fraudulent", "count"), Fraud=("Fraudulent", "sum"))
            .reset_index()
        )
        monthly["YearMonth"] = monthly["Transaction_Date"].astype(str)
        monthly["Fraud Rate (%)"] = (monthly["Fraud"] / monthly["Total"] * 100).round(2)
        fig = px.line(
            monthly,
            x="YearMonth",
            y="Fraud Rate (%)",
            markers=True,
            labels={"YearMonth": "Month", "Fraud Rate (%)": "Monthly Fraud Rate (%)"},
        )
        fig.update_traces(
            line=dict(color=RED, width=2.5), marker=dict(color=RED, size=8)
        )
        blayout(fig, "Monthly Fraud Rate Trend", 400)
        fig.update_xaxes(tickangle=45)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "<div class='sec-head'>Fraud Rate by Payment Method & Merchant Category</div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        pm = (
            df.groupby("Payment_Method")["Fraudulent"]
            .agg(["sum", "count"])
            .reset_index()
        )
        pm["Fraud Rate (%)"] = (pm["sum"] / pm["count"] * 100).round(2)
        fig = px.bar(
            pm,
            x="Payment_Method",
            y="Fraud Rate (%)",
            color="Payment_Method",
            color_discrete_sequence=PAL,
            text="Fraud Rate (%)",
            labels={
                "Payment_Method": "Payment Method",
                "Fraud Rate (%)": "Fraud Rate (%)",
            },
        )
        fig.update_traces(texttemplate="%{text:.2f}%", **BTS, width=0.55)
        blayout(fig, "Fraud Rate by Payment Method", 400)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        mc = (
            df.groupby("Merchant_Category")["Fraudulent"]
            .agg(["sum", "count"])
            .reset_index()
        )
        mc["Fraud Rate (%)"] = (mc["sum"] / mc["count"] * 100).round(2)
        fig = px.bar(
            mc,
            x="Merchant_Category",
            y="Fraud Rate (%)",
            color="Merchant_Category",
            color_discrete_sequence=PAL,
            text="Fraud Rate (%)",
            labels={
                "Merchant_Category": "Merchant Category",
                "Fraud Rate (%)": "Fraud Rate (%)",
            },
        )
        fig.update_traces(texttemplate="%{text:.2f}%", **BTS, width=0.55)
        blayout(fig, "Fraud Rate by Merchant Category", 400)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "<div class='sec-head'>Risk Score Distribution</div>", unsafe_allow_html=True
    )
    fig = px.histogram(
        df,
        x="Risk_Score",
        nbins=25,
        color="Fraudulent",
        color_discrete_map={0: BLUE, 1: RED},
        barmode="overlay",
        opacity=0.75,
        labels={
            "Risk_Score": "Risk Score (0–100)",
            "count": "Number of Transactions",
            "Fraudulent": "Type",
        },
    )
    fig.for_each_trace(
        lambda t: t.update(name="Legitimate" if t.name == "0" else "Fraudulent")
    )
    blayout(fig, "Risk Score Distribution: Fraudulent vs Legitimate Overlap", 380)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ─── FRAUD DETECTION ─────────────────────────────────────────────────────────
def page_fraud_detection():
    topbar("Fraud Detection", "ML Classifiers")
    tab1, tab2 = st.tabs(["Predict Transaction", "Model Performance"])

    with tab1:
        st.markdown(
            "<div class='sec-head'>Enter Transaction Details</div>",
            unsafe_allow_html=True,
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            amt = st.number_input(
                "Transaction Amount (Rs.)", 10.0, 5000.0, 1500.0, 50.0
            )
            bal = st.number_input(
                "Account Balance (Rs.)", 1000.0, 500000.0, 100000.0, 1000.0
            )
            inc = st.number_input(
                "Customer Income (Rs.)", 10000.0, 500000.0, 80000.0, 5000.0
            )
        with c2:
            spend = st.number_input(
                "Avg Monthly Spending (Rs.)", 1000.0, 100000.0, 20000.0, 1000.0
            )
            freq = st.number_input("Transaction Frequency", 1, 100, 20, 1)
            risk = st.slider("Risk Score (0–100)", 1, 100, 50)
        with c3:
            age = st.number_input("Customer Age", 18, 80, 35, 1)
            algo = st.selectbox("Select Algorithm", list(models.keys()))

        if st.button("Run Fraud Analysis"):
            m = models[algo]
            Xi = [[amt, bal, inc, spend, freq, risk, age]]
            pred = m.predict(Xi)[0]
            prob = m.predict_proba(Xi)[0][1] if hasattr(m, "predict_proba") else 0.5

            if pred == 1:
                st.markdown(
                    f"<div class='res-fraud'>⚠️ FRAUDULENT TRANSACTION DETECTED — Confidence: {prob*100:.1f}% &nbsp;|&nbsp; Model: {algo}</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"<div class='res-legit'>✅ LEGITIMATE TRANSACTION — Fraud Probability: {prob*100:.1f}% &nbsp;|&nbsp; Model: {algo}</div>",
                    unsafe_allow_html=True,
                )

            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(prob * 100, 1),
                    number=dict(
                        suffix="%", font=dict(color="#111827", size=32, family=C_FONT)
                    ),
                    gauge=dict(
                        axis=dict(
                            range=[0, 100],
                            tickfont=dict(color="#374151", size=12, family=C_FONT),
                        ),
                        bar=dict(color=RED if pred == 1 else GREEN, thickness=0.28),
                        bgcolor="#F9FAFB",
                        bordercolor="#E5E7EB",
                        steps=[
                            dict(range=[0, 30], color="#DCFCE7"),
                            dict(range=[30, 70], color="#FEF9C3"),
                            dict(range=[70, 100], color="#FEE2E2"),
                        ],
                        threshold=dict(line=dict(color="#111827", width=3), value=50),
                    ),
                    title=dict(
                        text="Fraud Probability Score",
                        font=dict(color="#111827", size=14, family=C_FONT),
                    ),
                )
            )
            fig.update_layout(
                paper_bgcolor="#FFFFFF", height=290, margin=dict(t=55, b=15, l=30, r=30)
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        rows = []
        for name, mdl in models.items():
            yp = mdl.predict(X_test)
            rows.append(
                {
                    "Model": name,
                    "Accuracy (%)": round(accuracy_score(y_test, yp) * 100, 2),
                    "Precision (%)": round(
                        precision_score(y_test, yp, zero_division=0) * 100, 2
                    ),
                    "Recall (%)": round(
                        recall_score(y_test, yp, zero_division=0) * 100, 2
                    ),
                    "F1 Score (%)": round(
                        f1_score(y_test, yp, zero_division=0) * 100, 2
                    ),
                }
            )
        mdf = pd.DataFrame(rows)
        st.dataframe(mdf.set_index("Model"), use_container_width=True)

        fig = px.bar(
            mdf.melt(id_vars="Model", var_name="Metric", value_name="Score (%)"),
            x="Metric",
            y="Score (%)",
            color="Model",
            barmode="group",
            text="Score (%)",
            color_discrete_sequence=[BLUE, AMBER, GREEN],
            labels={"Metric": "Performance Metric", "Score (%)": "Score (%)"},
        )
        fig.update_traces(texttemplate="%{text:.1f}%", **BTS)
        blayout(fig, "Model Performance Comparison — All Metrics", 430)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            "<div class='sec-head'>Confusion Matrix</div>", unsafe_allow_html=True
        )
        sel = st.selectbox("Select Model", list(models.keys()), key="cm")
        yp_s = models[sel].predict(X_test)
        cm = confusion_matrix(y_test, yp_s)
        fig = px.imshow(
            cm,
            labels=dict(x="Predicted Label", y="Actual Label", color="Count"),
            x=["Legitimate", "Fraudulent"],
            y=["Legitimate", "Fraudulent"],
            text_auto=True,
            color_continuous_scale=[[0, "#EFF6FF"], [1, "#1D4ED8"]],
        )
        fig.update_traces(textfont=dict(color="#111827", size=20, family=C_FONT))
        blayout(fig, f"Confusion Matrix — {sel}", 380)
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            "<div class='sec-head'>Feature Importance — Random Forest</div>",
            unsafe_allow_html=True,
        )
        feats = [
            "Transaction Amount",
            "Account Balance",
            "Customer Income",
            "Avg Monthly Spending",
            "Transaction Frequency",
            "Risk Score",
            "Customer Age",
        ]
        fi = pd.DataFrame(
            {
                "Feature": feats,
                "Importance": models["Random Forest"].feature_importances_,
            }
        ).sort_values("Importance")
        fig = px.bar(
            fi,
            x="Importance",
            y="Feature",
            orientation="h",
            text="Importance",
            color="Importance",
            color_continuous_scale=[[0, "#BFDBFE"], [1, BLUE]],
            labels={"Importance": "Feature Importance Score", "Feature": ""},
        )
        fig.update_traces(
            texttemplate="%{text:.3f}",
            textfont=dict(color="#111827", size=12, family=C_FONT),
            textposition="outside",
            cliponaxis=False,
        )
        blayout(fig, "Feature Importance Scores — Random Forest", 400)
        fig.update_coloraxes(showscale=False)
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ─── CUSTOMER SEGMENTS ────────────────────────────────────────────────────────
def page_segments():
    topbar("Customer Segmentation", "K-Means Clustering")
    seg = run_kmeans(df)
    counts = seg["Segment"].value_counts()

    kpis_html = f"""<div class='kpi-grid'>
      {kpi_html("Low Risk Customers", f"{counts.get('Low Risk',0):,}", f"{counts.get('Low Risk',0)/len(seg)*100:.1f}% of total", "green")}
      {kpi_html("Medium Risk Customers", f"{counts.get('Medium Risk',0):,}", f"{counts.get('Medium Risk',0)/len(seg)*100:.1f}% of total", "amber")}
      {kpi_html("High Risk Customers", f"{counts.get('High Risk',0):,}", f"{counts.get('High Risk',0)/len(seg)*100:.1f}% of total", "red")}
    </div>"""
    st.markdown(kpis_html, unsafe_allow_html=True)

    st.markdown(
        "<div class='sec-head'>Customer Clusters: Annual Income vs Monthly Spending</div>",
        unsafe_allow_html=True,
    )
    sample = seg.sample(min(2500, len(seg)), random_state=42)
    fig = px.scatter(
        sample,
        x="Customer_Income",
        y="Average_Monthly_Spending",
        color="Segment",
        opacity=0.6,
        color_discrete_map={"Low Risk": GREEN, "Medium Risk": AMBER, "High Risk": RED},
        labels={
            "Customer_Income": "Annual Income (Rs.)",
            "Average_Monthly_Spending": "Average Monthly Spending (Rs.)",
        },
    )
    fig.update_traces(marker=dict(size=7))
    blayout(fig, "Customer Risk Segments — Income vs Spending (K-Means)", 460)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        profile = (
            seg.groupby("Segment")[
                [
                    "Customer_Income",
                    "Average_Monthly_Spending",
                    "Transaction_Amount",
                    "Transaction_Frequency",
                ]
            ]
            .mean()
            .reset_index()
        )
        fig = px.bar(
            profile.melt(
                id_vars="Segment", var_name="Feature", value_name="Average Value"
            ),
            x="Feature",
            y="Average Value",
            color="Segment",
            barmode="group",
            text="Average Value",
            color_discrete_map={
                "Low Risk": GREEN,
                "Medium Risk": AMBER,
                "High Risk": RED,
            },
            labels={"Feature": "Customer Feature", "Average Value": "Average Value"},
        )
        fig.update_traces(texttemplate="%{text:,.0f}", **BTS)
        blayout(fig, "Average Feature Values per Risk Segment", 420)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.box(
            seg,
            x="Segment",
            y="Transaction_Amount",
            color="Segment",
            color_discrete_map={
                "Low Risk": GREEN,
                "Medium Risk": AMBER,
                "High Risk": RED,
            },
            labels={
                "Transaction_Amount": "Transaction Amount (Rs.)",
                "Segment": "Risk Segment",
            },
        )
        blayout(fig, "Transaction Amount Distribution per Risk Segment", 420)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ─── TREND FORECAST ───────────────────────────────────────────────────────────
def page_forecast():
    topbar("Trend Forecast", "Linear Regression Projections")
    monthly = (
        df.groupby(df["Transaction_Date"].dt.to_period("M"))
        .agg(
            Total=("Fraudulent", "count"),
            Fraud=("Fraudulent", "sum"),
            Amount=("Transaction_Amount", "sum"),
        )
        .reset_index()
    )
    monthly["YearMonth"] = monthly["Transaction_Date"].astype(str)
    monthly["Fraud Rate (%)"] = (monthly["Fraud"] / monthly["Total"] * 100).round(2)
    monthly = monthly.reset_index(drop=True)

    h = int(
        st.selectbox(
            "Select Forecast Horizon", ["3 Months", "6 Months", "12 Months"]
        ).split()[0]
    )
    Xt = np.arange(len(monthly)).reshape(-1, 1)
    lr_c = LinearRegression().fit(Xt, monthly["Fraud"].values)
    lr_r = LinearRegression().fit(Xt, monthly["Fraud Rate (%)"].values)
    lr_a = LinearRegression().fit(Xt, monthly["Amount"].values)
    fi = np.arange(len(monthly), len(monthly) + h).reshape(-1, 1)
    fl = [f"+{i+1}M" for i in range(h)]
    pc = lr_c.predict(fi).clip(0)
    pr = lr_r.predict(fi).clip(0)
    pa = lr_a.predict(fi).clip(0)

    kpis_html = f"""<div class='kpi-grid'>
      {kpi_html("Projected Fraud Cases", f"{int(pc.mean())}/mo", f"average over {h} months", "red")}
      {kpi_html("Projected Fraud Rate", f"{pr.mean():.2f}%", f"average over {h} months", "amber")}
      {kpi_html("Projected Volume", f"Rs.{pa.mean():,.0f}", f"average over {h} months", "")}
    </div>"""
    st.markdown(kpis_html, unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["YearMonth"],
            y=monthly["Fraud"],
            mode="lines+markers",
            name="Historical Data",
            line=dict(color=BLUE, width=2.5),
            marker=dict(size=7, color=BLUE),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fl,
            y=pc,
            mode="lines+markers",
            name="Forecast",
            line=dict(color=RED, width=2, dash="dash"),
            marker=dict(size=9, symbol="diamond", color=RED),
        )
    )
    blayout(fig, "Monthly Fraud Cases: Historical Data vs Forecast", 430)
    fig.update_xaxes(tickangle=45)
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        fig2 = px.bar(
            monthly,
            x="YearMonth",
            y="Fraud Rate (%)",
            color="Fraud Rate (%)",
            text="Fraud Rate (%)",
            color_continuous_scale=[[0, "#DCFCE7"], [0.5, "#FEF9C3"], [1, "#FEE2E2"]],
            labels={"YearMonth": "Month", "Fraud Rate (%)": "Fraud Rate (%)"},
        )
        fig2.update_traces(
            texttemplate="%{text:.1f}%",
            textfont=dict(color="#111827", size=10, family=C_FONT),
            textposition="outside",
            cliponaxis=False,
        )
        blayout(fig2, "Monthly Fraud Rate (%) — Historical", 400)
        fig2.update_coloraxes(showscale=False)
        fig2.update_xaxes(tickangle=45)
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        fig3 = go.Figure(
            go.Scatter(
                x=monthly["YearMonth"],
                y=monthly["Amount"],
                mode="lines",
                fill="tozeroy",
                fillcolor="rgba(91,155,213,0.12)",
                line=dict(color=BLUE, width=2),
                name="Transaction Volume",
            )
        )
        blayout(fig3, "Monthly Total Transaction Volume (Rs.)", 400)
        fig3.update_xaxes(tickangle=45)
        fig3.update_yaxes(title_text="Total Volume (Rs.)")
        st.plotly_chart(fig3, use_container_width=True)

    st.markdown(
        "<div class='sec-head'>Forecast Summary Table</div>", unsafe_allow_html=True
    )
    fdf = pd.DataFrame(
        {
            "Period": fl,
            "Predicted Fraud Cases": pc.round(0).astype(int),
            "Fraud Rate (%)": pr.round(2),
            "Volume (Rs.)": pa.round(0).astype(int),
        }
    )
    st.dataframe(fdf.set_index("Period"), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ─── FINANCIAL ANALYTICS ──────────────────────────────────────────────────────
def page_analytics():
    topbar("Financial Analytics", "Business Intelligence")

    st.markdown(
        "<div class='sec-head'>Risk Tier Analysis</div>", unsafe_allow_html=True
    )
    col1, col2 = st.columns(2)
    with col1:
        tv = df["Risk_Tier"].value_counts().reset_index()
        tv.columns = ["Tier", "Count"]
        fig = px.pie(
            tv,
            names="Tier",
            values="Count",
            color="Tier",
            hole=0.45,
            color_discrete_map={
                "Low Risk": GREEN,
                "Medium Risk": AMBER,
                "High Risk": RED,
            },
        )
        fig.update_traces(
            textfont=dict(color="#111827", size=14, family=C_FONT),
            textinfo="label+percent",
            marker=dict(line=dict(color="#FFFFFF", width=2.5)),
            pull=[0.03, 0.03, 0.03],
        )
        blayout(fig, "Transaction Distribution by Risk Tier", 420)
        fig.update_layout(
            legend=dict(
                orientation="h", yanchor="bottom", y=-0.18, xanchor="center", x=0.5
            )
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        tf = df.groupby("Risk_Tier")["Fraudulent"].mean().reset_index()
        tf.columns = ["Tier", "Fraud Rate"]
        tf["Fraud Rate (%)"] = (tf["Fraud Rate"] * 100).round(2)
        fig = px.bar(
            tf,
            x="Tier",
            y="Fraud Rate (%)",
            color="Tier",
            text="Fraud Rate (%)",
            color_discrete_map={
                "Low Risk": GREEN,
                "Medium Risk": AMBER,
                "High Risk": RED,
            },
            labels={"Tier": "Risk Tier", "Fraud Rate (%)": "Fraud Rate (%)"},
        )
        fig.update_traces(texttemplate="%{text:.2f}%", **BTS, width=0.45)
        blayout(fig, "Fraud Rate per Risk Tier", 420)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "<div class='sec-head'>Device Type & Transaction Type Analysis</div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        dv = df.groupby("Device_Type")["Fraudulent"].agg(["sum", "count"]).reset_index()
        dv["Fraud Rate (%)"] = (dv["sum"] / dv["count"] * 100).round(2)
        fig = px.bar(
            dv,
            x="Device_Type",
            y="Fraud Rate (%)",
            color="Device_Type",
            text="Fraud Rate (%)",
            color_discrete_sequence=PAL,
            labels={"Device_Type": "Device Type", "Fraud Rate (%)": "Fraud Rate (%)"},
        )
        fig.update_traces(texttemplate="%{text:.2f}%", **BTS, width=0.5)
        blayout(fig, "Fraud Rate by Device Type", 400)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        tt = (
            df.groupby("Transaction_Type")["Fraudulent"]
            .agg(["sum", "count"])
            .reset_index()
        )
        tt["Fraud Rate (%)"] = (tt["sum"] / tt["count"] * 100).round(2)
        fig = px.bar(
            tt,
            x="Transaction_Type",
            y="Fraud Rate (%)",
            color="Transaction_Type",
            text="Fraud Rate (%)",
            color_discrete_sequence=[BLUE, TEAL, VIOLET],
            labels={
                "Transaction_Type": "Transaction Type",
                "Fraud Rate (%)": "Fraud Rate (%)",
            },
        )
        fig.update_traces(texttemplate="%{text:.2f}%", **BTS, width=0.5)
        blayout(fig, "Fraud Rate by Transaction Type", 400)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown(
        "<div class='sec-head'>Top 10 Customers by Total Spending</div>",
        unsafe_allow_html=True,
    )
    top = (
        df.groupby("Customer_ID")
        .agg(
            Total_Spent=("Transaction_Amount", "sum"),
            Transactions=("Transaction_ID", "count"),
            Fraud_Count=("Fraudulent", "sum"),
        )
        .sort_values("Total_Spent", ascending=False)
        .head(10)
        .reset_index()
    )
    fig = px.bar(
        top,
        x="Customer_ID",
        y="Total_Spent",
        color="Fraud_Count",
        text="Total_Spent",
        color_continuous_scale=[[0, GREEN], [0.5, AMBER], [1, RED]],
        labels={
            "Customer_ID": "Customer ID",
            "Total_Spent": "Total Amount Spent (Rs.)",
            "Fraud_Count": "Fraud Transactions",
        },
    )
    fig.update_traces(
        texttemplate="Rs.%{text:,.0f}",
        textfont=dict(color="#111827", size=10, family=C_FONT),
        textposition="outside",
        cliponaxis=False,
    )
    blayout(fig, "Top 10 Customers by Total Spending (Colour = Fraud Count)", 420)
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)


# ─── REPORT ───────────────────────────────────────────────────────────────────
def page_report():
    topbar("Report", "Downloads & Summary Tables")

    total = len(df)
    fraud_n = int(df["Fraudulent"].sum())
    fraud_r = df["Fraudulent"].mean() * 100
    avg_rs = df["Risk_Score"].mean()
    avg_amt = df["Transaction_Amount"].mean()

    kpis_html = f"""<div class='kpi-grid'>
      {kpi_html("Total Transactions", f"{total:,}", "in dataset", "")}
      {kpi_html("Fraud Cases", f"{fraud_n:,}", f"{fraud_r:.2f}% rate", "red")}
      {kpi_html("Avg Risk Score", f"{avg_rs:.1f}", "out of 100", "amber")}
      {kpi_html("Avg Txn Amount", f"Rs.{avg_amt:,.0f}", "per transaction", "green")}
    </div>"""
    st.markdown(kpis_html, unsafe_allow_html=True)

    st.markdown(
        "<div class='sec-head'>1. Fraud Prediction Results (Random Forest)</div>",
        unsafe_allow_html=True,
    )
    feats = [
        "Transaction_Amount",
        "Account_Balance",
        "Customer_Income",
        "Average_Monthly_Spending",
        "Transaction_Frequency",
        "Risk_Score",
        "Customer_Age",
    ]
    rf_preds = models["Random Forest"].predict(df[feats])
    rf_probs = models["Random Forest"].predict_proba(df[feats])[:, 1]
    pred_df = df[
        [
            "Transaction_ID",
            "Customer_ID",
            "Transaction_Amount",
            "Risk_Score",
            "Fraudulent",
        ]
    ].copy()
    pred_df["RF_Prediction"] = rf_preds
    pred_df["Fraud_Probability (%)"] = (rf_probs * 100).round(2)
    pred_df["Result"] = pred_df["RF_Prediction"].map({0: "Legitimate", 1: "Fraudulent"})

    tp = int(((pred_df["Fraudulent"] == 1) & (pred_df["RF_Prediction"] == 1)).sum())
    fp = int(((pred_df["Fraudulent"] == 0) & (pred_df["RF_Prediction"] == 1)).sum())
    fn = int(((pred_df["Fraudulent"] == 1) & (pred_df["RF_Prediction"] == 0)).sum())

    kpis_html2 = f"""<div class='kpi-grid'>
      {kpi_html("True Positives", f"{tp}", "correctly caught", "green")}
      {kpi_html("False Positives", f"{fp}", "legitimate flagged", "amber")}
      {kpi_html("False Negatives", f"{fn}", "missed fraud", "red")}
    </div>"""
    st.markdown(kpis_html2, unsafe_allow_html=True)
    st.dataframe(pred_df.head(100), use_container_width=True)
    st.download_button(
        "Download Fraud Predictions CSV",
        data=pred_df.to_csv(index=False).encode(),
        file_name="fraud_predictions.csv",
        mime="text/csv",
    )

    st.markdown(
        "<div class='sec-head'>2. Model Performance Report</div>",
        unsafe_allow_html=True,
    )
    rows = []
    for name, mdl in models.items():
        yp = mdl.predict(X_test)
        rows.append(
            {
                "Model": name,
                "Accuracy (%)": round(accuracy_score(y_test, yp) * 100, 2),
                "Precision (%)": round(
                    precision_score(y_test, yp, zero_division=0) * 100, 2
                ),
                "Recall (%)": round(recall_score(y_test, yp, zero_division=0) * 100, 2),
                "F1 Score (%)": round(f1_score(y_test, yp, zero_division=0) * 100, 2),
            }
        )
    mdf = pd.DataFrame(rows)
    st.dataframe(mdf.set_index("Model"), use_container_width=True)
    st.download_button(
        "Download Model Performance CSV",
        data=mdf.to_csv(index=False).encode(),
        file_name="model_performance.csv",
        mime="text/csv",
    )

    st.markdown(
        "<div class='sec-head'>3. Customer Segmentation Report</div>",
        unsafe_allow_html=True,
    )
    seg = run_kmeans(df)
    seg_s = (
        seg.groupby("Segment")
        .agg(
            Count=("Customer_Income", "count"),
            Avg_Income=("Customer_Income", "mean"),
            Avg_Spending=("Average_Monthly_Spending", "mean"),
            Avg_Txn=("Transaction_Amount", "mean"),
            Avg_Freq=("Transaction_Frequency", "mean"),
        )
        .round(2)
    )
    st.dataframe(seg_s, use_container_width=True)
    st.download_button(
        "Download Cluster Results CSV",
        data=seg_s.reset_index().to_csv(index=False).encode(),
        file_name="cluster_results.csv",
        mime="text/csv",
    )

    st.markdown(
        "<div class='sec-head'>4. Fraud Forecast — 12 Months</div>",
        unsafe_allow_html=True,
    )
    monthly = (
        df.groupby(df["Transaction_Date"].dt.to_period("M"))
        .agg(
            Total=("Fraudulent", "count"),
            Fraud=("Fraudulent", "sum"),
            Amount=("Transaction_Amount", "sum"),
        )
        .reset_index()
    )
    monthly["YearMonth"] = monthly["Transaction_Date"].astype(str)
    monthly["Fraud Rate (%)"] = (monthly["Fraud"] / monthly["Total"] * 100).round(2)
    monthly = monthly.reset_index(drop=True)
    Xt = np.arange(len(monthly)).reshape(-1, 1)
    fi = np.arange(len(monthly), len(monthly) + 12).reshape(-1, 1)
    fl = [f"+{i+1}M" for i in range(12)]
    fdf = pd.DataFrame(
        {
            "Period": fl,
            "Predicted Fraud Cases": LinearRegression()
            .fit(Xt, monthly["Fraud"].values)
            .predict(fi)
            .clip(0)
            .round(0)
            .astype(int),
            "Fraud Rate (%)": LinearRegression()
            .fit(Xt, monthly["Fraud Rate (%)"].values)
            .predict(fi)
            .clip(0)
            .round(2),
            "Volume (Rs.)": LinearRegression()
            .fit(Xt, monthly["Amount"].values)
            .predict(fi)
            .clip(0)
            .round(0)
            .astype(int),
        }
    )
    st.dataframe(fdf.set_index("Period"), use_container_width=True)
    st.download_button(
        "Download Forecast CSV",
        data=fdf.to_csv(index=False).encode(),
        file_name="forecast_results.csv",
        mime="text/csv",
    )

    st.markdown(
        "<div class='sec-head'>5. Payment Method & Merchant Category Summary</div>",
        unsafe_allow_html=True,
    )
    col1, col2 = st.columns(2)
    with col1:
        pm = (
            df.groupby("Payment_Method")
            .agg(
                Total=("Fraudulent", "count"),
                Fraud=("Fraudulent", "sum"),
                Avg_Amount=("Transaction_Amount", "mean"),
            )
            .round(2)
        )
        pm["Fraud Rate (%)"] = (pm["Fraud"] / pm["Total"] * 100).round(2)
        st.markdown("**Payment Method**")
        st.dataframe(pm, use_container_width=True)
    with col2:
        mc = (
            df.groupby("Merchant_Category")
            .agg(
                Total=("Fraudulent", "count"),
                Fraud=("Fraudulent", "sum"),
                Avg_Amount=("Transaction_Amount", "mean"),
            )
            .round(2)
        )
        mc["Fraud Rate (%)"] = (mc["Fraud"] / mc["Total"] * 100).round(2)
        st.markdown("**Merchant Category**")
        st.dataframe(mc, use_container_width=True)
    combined = pd.concat([pm.reset_index(), mc.reset_index()], ignore_index=True)
    st.download_button(
        "Download Analytics CSV",
        data=combined.to_csv(index=False).encode(),
        file_name="payment_merchant_analytics.csv",
        mime="text/csv",
    )

    st.markdown(
        "<div class='sec-head'>6. Full Dataset Export</div>", unsafe_allow_html=True
    )
    st.dataframe(df.head(50), use_container_width=True)
    st.download_button(
        "Download Full Dataset CSV",
        data=df.to_csv(index=False).encode(),
        file_name="fraud_detection_full.csv",
        mime="text/csv",
    )
    st.markdown("</div>", unsafe_allow_html=True)


# ─── APP SHELL ────────────────────────────────────────────────────────────────
def page_app():
    st.markdown(
        """
    <style>
    [data-testid="stSidebar"] { display: flex !important; }
    [data-testid="collapsedControl"] { display: flex !important; }
    .main { background: #F5F0E8; }
    </style>""",
        unsafe_allow_html=True,
    )

    render_sidebar()

    nav = st.session_state.active_nav
    is_logged = st.session_state.logged_in

    if nav == "Dashboard":
        page_dashboard()
    elif nav == "Fraud Detection":
        if is_logged:
            page_fraud_detection()
        else:
            locked_page("Fraud Detection")
    elif nav == "Customer Segments":
        if is_logged:
            page_segments()
        else:
            locked_page("Customer Segments")
    elif nav == "Trend Forecast":
        if is_logged:
            page_forecast()
        else:
            locked_page("Trend Forecast")
    elif nav == "Financial Analytics":
        if is_logged:
            page_analytics()
        else:
            locked_page("Financial Analytics")
    elif nav == "Report":
        page_report()


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ═══════════════════════════════════════════════════════════════════════════════
p = st.session_state.page
if p == "landing":
    page_landing()
elif p == "login":
    page_login()
elif p == "register":
    page_register()
elif p == "app":
    page_app()