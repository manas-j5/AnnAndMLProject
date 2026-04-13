import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Pipeline Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── INJECT CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg-primary: #0d1117;
  --bg-card: #161b27;
  --bg-card2: #1e2639;
  --accent1: #6366f1;
  --accent2: #8b5cf6;
  --accent3: #06b6d4;
  --accent4: #10b981;
  --accent5: #f59e0b;
  --text-primary: #ffffff;
  --text-secondary: #c9d1e0;
  --text-muted: #8892a4;
  --border: rgba(99,102,241,0.3);
  --glow: 0 0 24px rgba(99,102,241,0.35);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    background-color: var(--bg-primary);
    color: var(--text-primary);
}

/* Hide default streamlit elements */
#MainMenu, footer, header {visibility: hidden;}
.block-container {padding: 1.5rem 2rem 2rem 2rem !important; max-width: 100% !important;}

/* ── HERO HEADER ── */
.hero-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--glow);
}
.hero-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle at 30% 50%, rgba(99,102,241,0.08) 0%, transparent 60%),
                radial-gradient(circle at 70% 50%, rgba(139,92,246,0.08) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    color: #ffffff;
    text-shadow: 0 0 30px rgba(139,92,246,0.6), 0 2px 4px rgba(0,0,0,0.5);
    margin: 0;
    line-height: 1.15;
    letter-spacing: -0.5px;
}
.hero-title span.accent {
    background: linear-gradient(135deg, #818cf8, #c084fc);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.hero-sub {
    color: #b0bdd0;
    font-size: 1rem;
    margin-top: 0.6rem;
    font-weight: 400;
}

/* ── PIPELINE STEPS BAR ── */
.pipeline-bar {
    display: flex;
    align-items: stretch;
    gap: 0;
    margin-bottom: 2rem;
    overflow-x: auto;
    padding-bottom: 4px;
}
.step-box {
    flex: 1 1 0;
    min-width: 90px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 1rem 0.6rem;
    background: var(--bg-card);
    border: 1px solid var(--border);
    cursor: pointer;
    transition: all 0.3s ease;
    position: relative;
    text-align: center;
}
.step-box:first-child { border-radius: 14px 0 0 14px; }
.step-box:last-child  { border-radius: 0 14px 14px 0; }
.step-box:not(:first-child) { border-left: none; }
.step-box.active {
    background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(139,92,246,0.2));
    border-color: var(--accent1);
    box-shadow: 0 0 20px rgba(99,102,241,0.3);
}
.step-box.done {
    background: linear-gradient(135deg, rgba(16,185,129,0.1), rgba(6,182,212,0.1));
    border-color: var(--accent4);
}
.step-box .step-num {
    font-size: 0.62rem;
    font-weight: 700;
    color: #6b7a99;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-bottom: 0.3rem;
}
.step-box.active .step-num { color: #a5b4fc; }
.step-box.done .step-num   { color: var(--accent4); }
.step-icon { font-size: 1.4rem; margin-bottom: 0.3rem; }
.step-label {
    font-size: 0.68rem;
    font-weight: 700;
    color: #c9d1e0;
    line-height: 1.25;
    letter-spacing: 0.2px;
}
.step-box.active .step-label { color: #ffffff; }
.step-box.done .step-label   { color: #6ee7b7; }
.connector {
    width: 28px;
    height: 2px;
    background: linear-gradient(90deg, var(--accent1), var(--accent2));
    align-self: center;
    opacity: 0.4;
    flex-shrink: 0;
}

/* ── SECTION CARD ── */
.section-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.8rem 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.3);
    position: relative;
    overflow: hidden;
}
.section-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent1), var(--accent2), var(--accent3));
    border-radius: 16px 16px 0 0;
}
.section-title {
    font-size: 1.4rem;
    font-weight: 800;
    color: #ffffff;
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 1.2rem;
    text-shadow: 0 1px 3px rgba(0,0,0,0.4);
    letter-spacing: -0.2px;
}
.badge {
    display: inline-flex;
    align-items: center;
    padding: 0.2rem 0.7rem;
    border-radius: 99px;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    text-transform: uppercase;
}
.badge-purple { background: rgba(99,102,241,0.2); color: #818cf8; border: 1px solid rgba(99,102,241,0.4); }
.badge-cyan   { background: rgba(6,182,212,0.2);  color: #67e8f9; border: 1px solid rgba(6,182,212,0.4); }
.badge-green  { background: rgba(16,185,129,0.2); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.4); }
.badge-amber  { background: rgba(245,158,11,0.2); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
.badge-red    { background: rgba(239,68,68,0.2);  color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }

/* ── METRIC CARD ── */
.metric-grid { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
.metric-card {
    flex: 1 1 130px;
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1.2rem;
    text-align: center;
    transition: transform 0.2s;
}
.metric-card:hover { transform: translateY(-2px); }
.metric-val {
    font-size: 1.6rem;
    font-weight: 800;
    color: #a5b4fc;
    font-family: 'JetBrains Mono', monospace;
}
.metric-label { font-size: 0.72rem; color: #8892a4; font-weight: 600; text-transform: uppercase; letter-spacing: 0.8px; margin-top: 0.3rem; }

/* ── STAT INFO ROW ── */
.info-row {
    display: flex; gap: 0.8rem; flex-wrap: wrap; margin: 0.8rem 0;
}
.info-pill {
    background: var(--bg-card2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 0.5rem 1rem;
    font-size: 0.8rem;
    color: var(--text-secondary);
    display: flex; align-items: center; gap: 0.4rem;
}
.info-pill strong { color: var(--text-primary); }

/* ── BUTTON OVERRIDE ── */
.stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.4rem !important;
    transition: all 0.3s ease !important;
    font-family: 'Inter', sans-serif !important;
    letter-spacing: 0.3px !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.35) !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 22px rgba(99,102,241,0.55) !important;
}

/* ── SELECT / INPUT ── */
.stSelectbox > div > div, .stMultiSelect > div > div { background: var(--bg-card2) !important; border-color: var(--border) !important; }
.stSlider > div > div > div { background: var(--accent1) !important; }
.stNumberInput > div > div > input, .stTextInput > div > div > input {
    background: var(--bg-card2) !important;
    border-color: var(--border) !important;
    color: var(--text-primary) !important;
    border-radius: 8px !important;
}
.stCheckbox label { color: #c9d1e0 !important; }
.stRadio label { color: #c9d1e0 !important; }

/* ── STREAMLIT NATIVE HEADINGS ── */
h1, h2, h3, h4 { color: #ffffff !important; font-weight: 800 !important; }
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    color: #ffffff !important;
    font-weight: 800 !important;
}
.stMarkdown p strong, .stMarkdown strong { color: #ffffff !important; font-weight: 700 !important; }
.stMarkdown p { color: #c9d1e0 !important; }

/* ── EXPANDER ── */
.streamlit-expanderHeader {
    background: var(--bg-card2) !important;
    border-radius: 10px !important;
    border: 1px solid var(--border) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
}

/* ── DIVIDER ── */
hr { border-color: var(--border) !important; margin: 1.2rem 0 !important; }

/* ── STATUS BOXES ── */
.status-success {
    background: rgba(16,185,129,0.15);
    border: 1px solid rgba(16,185,129,0.5);
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    color: #a7f3d0;
    font-weight: 600;
    margin: 0.5rem 0;
}
.status-warning {
    background: rgba(245,158,11,0.15);
    border: 1px solid rgba(245,158,11,0.5);
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    color: #fde68a;
    font-weight: 600;
    margin: 0.5rem 0;
}
.status-error {
    background: rgba(239,68,68,0.15);
    border: 1px solid rgba(239,68,68,0.5);
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    color: #fecaca;
    font-weight: 600;
    margin: 0.5rem 0;
}
.status-info {
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.5);
    border-radius: 10px;
    padding: 0.8rem 1.2rem;
    color: #c7d2fe;
    font-weight: 600;
    margin: 0.5rem 0;
}

/* ── PROBLEM TYPE CARDS ── */
.prob-card {
    border: 2px solid var(--border);
    border-radius: 16px;
    padding: 2rem 1.5rem;
    text-align: center;
    cursor: pointer;
    transition: all 0.3s ease;
    background: var(--bg-card2);
}
.prob-card.selected {
    border-color: var(--accent1);
    background: rgba(99,102,241,0.15);
    box-shadow: 0 0 24px rgba(99,102,241,0.3);
}
.prob-card:hover { transform: translateY(-4px); box-shadow: 0 8px 30px rgba(0,0,0,0.3); }
.prob-card .pc-icon { font-size: 3rem; margin-bottom: 0.8rem; }
.prob-card .pc-title { font-size: 1.25rem; font-weight: 800; color: #ffffff; }
.prob-card .pc-desc  { font-size: 0.83rem; color: #b0bdd0; margin-top: 0.5rem; line-height: 1.5; }

/* scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--accent1); border-radius: 4px; }
</style>
""", unsafe_allow_html=True)

# ─── SESSION STATE INIT ──────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "current_step": 0,
        "problem_type": None,
        "df_raw": None,
        "df": None,
        "target_col": None,
        "feature_cols": [],
        "cleaned_df": None,
        "selected_features": [],
        "X_train": None, "X_test": None, "y_train": None, "y_test": None,
        "model_name": None,
        "model": None,
        "kfold_results": None,
        "test_results": None,
        "best_params": None,
        "step_done": [False]*10,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ─── IMPORTS (lazy heavy ones) ──────────────────────────────────────────────────
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.svm import SVC, SVR
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.cluster import KMeans, DBSCAN, OPTICS
from sklearn.model_selection import cross_val_score, KFold, GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, mutual_info_regression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                              mean_squared_error, r2_score, mean_absolute_error,
                              confusion_matrix, classification_report)
from scipy import stats
import io

# ─── HELPERS ────────────────────────────────────────────────────────────────────
STEP_INFO = [
    ("0","🎯","Problem\nType"),
    ("1","📂","Input\nData"),
    ("2","🔍","EDA"),
    ("3","🔧","Data\nEngineering"),
    ("4","⚡","Feature\nSelection"),
    ("5","✂️","Data\nSplit"),
    ("6","🤖","Model\nSelection"),
    ("7","🏋️","Training &\nK-Fold"),
    ("8","📊","Performance\nMetrics"),
    ("9","🎛️","Hyper\nTuning"),
]

def render_pipeline_bar():
    html = '<div class="pipeline-bar">'
    for i, (num, icon, label) in enumerate(STEP_INFO):
        css = "step-box"
        if i == st.session_state.current_step:
            css += " active"
        elif st.session_state.step_done[i]:
            css += " done"
        html += f'''
        <div class="{css}">
            <div class="step-num">STEP {num}</div>
            <div class="step-icon">{icon}</div>
            <div class="step-label">{label.replace(chr(10),"<br>")}</div>
        </div>'''
        if i < len(STEP_INFO)-1:
            html += '<div class="connector"></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

def nav_buttons(step_idx, can_proceed=True, back=True, next_label="Next Step →"):
    col1, col2, col3 = st.columns([1,6,1])
    with col1:
        if back and step_idx > 0:
            if st.button("← Back", key=f"back_{step_idx}"):
                st.session_state.current_step = step_idx - 1
                st.rerun()
    with col3:
        if can_proceed and step_idx < 9:
            if st.button(next_label, key=f"next_{step_idx}"):
                st.session_state.step_done[step_idx] = True
                st.session_state.current_step = step_idx + 1
                st.rerun()

def section(icon, title, badge_text=None, badge_cls="badge-purple"):
    badge = f'<span class="badge {badge_cls}">{badge_text}</span>' if badge_text else ""
    st.markdown(f'''
    <div class="section-title">{icon} {title} {badge}</div>
    ''', unsafe_allow_html=True)

def metric_row(items):
    html = '<div class="metric-grid">'
    for label, val in items:
        html += f'<div class="metric-card"><div class="metric-val">{val}</div><div class="metric-label">{label}</div></div>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

def status(msg, typ="info"):
    st.markdown(f'<div class="status-{typ}">{msg}</div>', unsafe_allow_html=True)

def plotly_theme():
    return dict(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(17,24,39,0.8)',
        font=dict(color='#94a3b8', family='Inter'),
        xaxis=dict(gridcolor='rgba(99,102,241,0.15)', zerolinecolor='rgba(99,102,241,0.2)'),
        yaxis=dict(gridcolor='rgba(99,102,241,0.15)', zerolinecolor='rgba(99,102,241,0.2)'),
    )

COLOR_SEQ = px.colors.qualitative.Bold

# ════════════════════════════════════════════════════════════════════════════════
# STEP 0 — PROBLEM TYPE
# ════════════════════════════════════════════════════════════════════════════════
def step_problem_type():
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("🎯", "Select Problem Type", "Step 0", "badge-purple")
    st.markdown('<p style="color:#94a3b8;margin-bottom:1.5rem;">Choose the machine learning task you want to solve. This determines the algorithms and metrics available throughout the pipeline.</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        sel_cls = "selected" if st.session_state.problem_type == "Classification" else ""
        st.markdown(f'''
        <div class="prob-card {sel_cls}" onclick="">
            <div class="pc-icon">🏷️</div>
            <div class="pc-title">Classification</div>
            <div class="pc-desc">Predict discrete categories or labels<br>Logistic Regression · SVM · Random Forest</div>
        </div>''', unsafe_allow_html=True)
        if st.button("Select Classification", key="sel_cls", use_container_width=True):
            st.session_state.problem_type = "Classification"
            st.rerun()
    with c2:
        sel_reg = "selected" if st.session_state.problem_type == "Regression" else ""
        st.markdown(f'''
        <div class="prob-card {sel_reg}" onclick="">
            <div class="pc-icon">📈</div>
            <div class="pc-title">Regression</div>
            <div class="pc-desc">Predict continuous numerical values<br>Linear Regression · SVR · Random Forest</div>
        </div>''', unsafe_allow_html=True)
        if st.button("Select Regression", key="sel_reg", use_container_width=True):
            st.session_state.problem_type = "Regression"
            st.rerun()

    if st.session_state.problem_type:
        status(f"✅ Problem type selected: **{st.session_state.problem_type}**", "success")
    else:
        status("⚠️ Please select a problem type to continue.", "warning")

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(0, can_proceed=st.session_state.problem_type is not None, back=False)

# ════════════════════════════════════════════════════════════════════════════════
# STEP 1 — INPUT DATA
# ════════════════════════════════════════════════════════════════════════════════
def step_input_data():
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("📂", "Input Data", "Step 1", "badge-cyan")

    upload_tab, sample_tab = st.tabs(["📁 Upload CSV", "🗂️ Use Sample Dataset"])

    with upload_tab:
        f = st.file_uploader("Upload your dataset (CSV)", type=["csv"], key="csv_upload")
        if f:
            df = pd.read_csv(f)
            st.session_state.df_raw = df.copy()
            st.session_state.df = df.copy()
            status(f"✅ File uploaded: **{f.name}** — {df.shape[0]} rows × {df.shape[1]} columns", "success")

    with sample_tab:
        st.markdown('<p style="color:#94a3b8;">Quick-start with a built-in dataset:</p>', unsafe_allow_html=True)
        sample = st.selectbox("Choose sample", ["Iris (Classification)", "Breast Cancer (Classification)",
                                                 "California Housing (Regression)", "Diabetes (Regression)"], key="sample_sel")
        if st.button("Load Sample Dataset", key="load_sample"):
            with st.spinner("Loading dataset..."):
                if "Iris" in sample:
                    from sklearn.datasets import load_iris
                    d = load_iris(as_frame=True)
                    df = d.frame
                elif "Breast Cancer" in sample:
                    from sklearn.datasets import load_breast_cancer
                    d = load_breast_cancer(as_frame=True)
                    df = d.frame
                elif "California" in sample:
                    from sklearn.datasets import fetch_california_housing
                    d = fetch_california_housing(as_frame=True)
                    df = d.frame
                else:
                    from sklearn.datasets import load_diabetes
                    d = load_diabetes(as_frame=True)
                    df = d.frame
                st.session_state.df_raw = df.copy()
                st.session_state.df = df.copy()
                status(f"✅ Loaded **{sample}** — {df.shape[0]} rows × {df.shape[1]} columns", "success")

    df = st.session_state.df
    if df is not None:
        st.markdown("---")
        target = st.selectbox("🎯 Select Target Feature", df.columns.tolist(), key="target_sel",
                              index=len(df.columns)-1)
        st.session_state.target_col = target
        feat_opts = [c for c in df.columns if c != target]
        chosen = st.multiselect("📌 Select Input Features", feat_opts, default=feat_opts, key="feat_sel")
        st.session_state.feature_cols = chosen

        if chosen:
            metric_row([
                ("Total Rows", f"{df.shape[0]:,}"),
                ("Total Cols", f"{df.shape[1]}"),
                ("Features Used", f"{len(chosen)}"),
                ("Missing Values", f"{df[chosen+[target]].isnull().sum().sum()}"),
                ("Data Types", f"{df[chosen].dtypes.value_counts().to_dict()}".replace("dtype('float64')","float")[:30]),
            ])

            st.markdown("**Data Preview**")
            st.dataframe(df[chosen+[target]].head(8).style.background_gradient(cmap='Blues', axis=None), use_container_width=True)

            # PCA Visualization
            st.markdown("---")
            section("📐", "Data Shape via PCA", "Dimensionality Reduction", "badge-amber")

            num_df = df[chosen].select_dtypes(include=np.number).dropna()
            if num_df.shape[1] >= 2 and num_df.shape[0] >= 4:
                n_comp = st.slider("PCA Components for visualization", 2, min(3, num_df.shape[1]), 2, key="pca_comp")
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(num_df)
                pca = PCA(n_components=n_comp)
                X_pca = pca.fit_transform(X_scaled)
                var_exp = pca.explained_variance_ratio_

                # Align target with PCA rows
                target_vals = df[target].loc[num_df.index]

                if n_comp == 2:
                    fig = px.scatter(
                        x=X_pca[:,0], y=X_pca[:,1],
                        color=target_vals.astype(str),
                        labels={"x":"PC1","y":"PC2","color":target},
                        title=f"PCA 2D — Explained Variance: PC1={var_exp[0]:.1%} PC2={var_exp[1]:.1%}",
                        color_discrete_sequence=COLOR_SEQ,
                        template="plotly_dark"
                    )
                else:
                    fig = px.scatter_3d(
                        x=X_pca[:,0], y=X_pca[:,1], z=X_pca[:,2],
                        color=target_vals.astype(str),
                        labels={"x":"PC1","y":"PC2","z":"PC3","color":target},
                        title=f"PCA 3D — PC1={var_exp[0]:.1%} PC2={var_exp[1]:.1%} PC3={var_exp[2]:.1%}",
                        color_discrete_sequence=COLOR_SEQ,
                        template="plotly_dark"
                    )
                fig.update_layout(**plotly_theme())
                st.plotly_chart(fig, use_container_width=True)

                # Scree plot
                full_pca = PCA()
                full_pca.fit(X_scaled)
                fig2 = go.Figure()
                fig2.add_trace(go.Bar(
                    x=[f"PC{i+1}" for i in range(min(10, num_df.shape[1]))],
                    y=full_pca.explained_variance_ratio_[:10]*100,
                    marker=dict(color='rgba(99,102,241,0.75)', line=dict(color='#6366f1', width=1)),
                    name="Individual"
                ))
                fig2.add_trace(go.Scatter(
                    x=[f"PC{i+1}" for i in range(min(10, num_df.shape[1]))],
                    y=np.cumsum(full_pca.explained_variance_ratio_[:10])*100,
                    mode='lines+markers', name="Cumulative",
                    line=dict(color='#c084fc', width=2.5),
                    marker=dict(size=7)
                ))
                fig2.update_layout(title="Scree Plot — Explained Variance", yaxis_title="Variance Explained (%)", **plotly_theme())
                st.plotly_chart(fig2, use_container_width=True)
            else:
                status("Need ≥2 numeric features for PCA.", "warning")

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(1, can_proceed=df is not None and bool(st.session_state.feature_cols))

# ════════════════════════════════════════════════════════════════════════════════
# STEP 2 — EDA
# ════════════════════════════════════════════════════════════════════════════════
def step_eda():
    df = st.session_state.df
    target = st.session_state.target_col
    feats = st.session_state.feature_cols

    if df is None:
        status("⚠️ Please upload/load data first.", "warning")
        nav_buttons(2); return

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("🔍", "Exploratory Data Analysis", "Step 2", "badge-cyan")

    sub_df = df[feats + ([target] if target and target not in feats else [])].copy()
    num_cols = sub_df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = sub_df.select_dtypes(exclude=np.number).columns.tolist()

    # Overview metrics
    metric_row([
        ("Rows", f"{sub_df.shape[0]:,}"),
        ("Columns", f"{sub_df.shape[1]}"),
        ("Numeric", f"{len(num_cols)}"),
        ("Categorical", f"{len(cat_cols)}"),
        ("Missing %", f"{(sub_df.isnull().sum().sum()/(sub_df.shape[0]*sub_df.shape[1])*100):.1f}%"),
        ("Duplicates", f"{sub_df.duplicated().sum()}"),
    ])

    t1, t2, t3, t4, t5 = st.tabs(["📊 Distributions", "🔥 Correlation", "🎯 Target Analysis", "📋 Statistics", "❓ Missing Values"])

    with t1:
        section("📊", "Feature Distributions", None)
        if num_cols:
            sel = st.selectbox("Select feature", num_cols, key="dist_feat")
            col1, col2 = st.columns(2)
            with col1:
                fig = px.histogram(sub_df, x=sel, nbins=40, color_discrete_sequence=["#6366f1"],
                                   marginal="box", template="plotly_dark", title=f"Distribution of {sel}")
                fig.update_layout(**plotly_theme())
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                if target and sub_df[target].nunique() <= 15:
                    fig2 = px.box(sub_df, x=target.astype(str) if hasattr(target,'astype') else target,
                                  y=sel, color=target,
                                  template="plotly_dark", title=f"{sel} by {target}",
                                  color_discrete_sequence=COLOR_SEQ)
                    fig2.update_layout(**plotly_theme())
                    st.plotly_chart(fig2, use_container_width=True)
                else:
                    fig2 = go.Figure()
                    fig2.add_trace(go.Violin(y=sub_df[sel], box_visible=True,
                                             meanline_visible=True, fillcolor='rgba(99,102,241,0.3)',
                                             line_color='#818cf8', name=sel))
                    fig2.update_layout(title=f"Violin: {sel}", **plotly_theme())
                    st.plotly_chart(fig2, use_container_width=True)

            # QQ plot
            from scipy.stats import probplot
            sample = sub_df[sel].dropna()
            (osm, osr), (slope, intercept, r) = probplot(sample, fit=True)
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=osm, y=osr, mode='markers',
                                      marker=dict(color='#818cf8', size=4, opacity=0.6), name='Data'))
            line_y = [slope*x+intercept for x in osm]
            fig3.add_trace(go.Scatter(x=list(osm), y=line_y, mode='lines',
                                      line=dict(color='#f59e0b', width=2), name='Normal fit'))
            fig3.update_layout(title=f"QQ-Plot: {sel} (R²={r**2:.3f})", **plotly_theme())
            st.plotly_chart(fig3, use_container_width=True)

    with t2:
        section("🔥", "Correlation Heatmap", None)
        if len(num_cols) >= 2:
            corr = sub_df[num_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                            color_continuous_scale=[[0,'#1e1b4b'],[0.5,'#7c3aed'],[1,'#f0abfc']],
                            template="plotly_dark", title="Pearson Correlation Matrix")
            fig.update_layout(**plotly_theme(), height=500)
            st.plotly_chart(fig, use_container_width=True)

            # Scatter matrix
            if len(num_cols) <= 6:
                fig2 = px.scatter_matrix(sub_df[num_cols[:6]], color=sub_df[target].astype(str) if target in sub_df.columns else None,
                                          color_discrete_sequence=COLOR_SEQ, template="plotly_dark",
                                          title="Scatter Matrix")
                fig2.update_traces(diagonal_visible=False)
                fig2.update_layout(**plotly_theme(), height=600)
                st.plotly_chart(fig2, use_container_width=True)

    with t3:
        section("🎯", "Target Feature Analysis", None)
        if target:
            col1, col2 = st.columns(2)
            with col1:
                if sub_df[target].nunique() <= 20:
                    vc = sub_df[target].value_counts().reset_index()
                    fig = px.pie(vc, names=vc.columns[0], values='count',
                                  color_discrete_sequence=COLOR_SEQ,
                                  template="plotly_dark", title=f"Target Distribution: {target}",
                                  hole=0.45)
                else:
                    fig = px.histogram(sub_df, x=target, nbins=40, template="plotly_dark",
                                       color_discrete_sequence=["#6366f1"], title=f"Target Distribution: {target}")
                fig.update_layout(**plotly_theme())
                st.plotly_chart(fig, use_container_width=True)
            with col2:
                if sub_df[target].dtype in [np.float64, np.int64]:
                    skew = sub_df[target].skew()
                    kurt = sub_df[target].kurtosis()
                    metric_row([("Skewness", f"{skew:.3f}"), ("Kurtosis", f"{kurt:.3f}"),
                                ("Mean", f"{sub_df[target].mean():.3f}"), ("Std", f"{sub_df[target].std():.3f}")])
                    fig2 = px.box(sub_df, y=target, template="plotly_dark",
                                  color_discrete_sequence=["#8b5cf6"], title=f"Box Plot: {target}")
                    fig2.update_layout(**plotly_theme())
                    st.plotly_chart(fig2, use_container_width=True)

    with t4:
        section("📋", "Descriptive Statistics", None)
        desc = sub_df[num_cols].describe().T
        desc["skew"] = sub_df[num_cols].skew()
        desc["kurtosis"] = sub_df[num_cols].kurtosis()
        st.dataframe(desc.style.background_gradient(cmap='RdPu', axis=0), use_container_width=True)

    with t5:
        section("❓", "Missing Values Analysis", None)
        miss = sub_df.isnull().sum().reset_index()
        miss.columns = ["Column", "Missing Count"]
        miss["Missing %"] = (miss["Missing Count"] / len(sub_df) * 100).round(2)
        miss = miss[miss["Missing Count"] > 0]
        if miss.empty:
            status("✅ No missing values found in the dataset!", "success")
        else:
            fig = px.bar(miss, x="Column", y="Missing %", color="Missing %",
                         color_continuous_scale=[[0,'#6366f1'],[1,'#ef4444']],
                         template="plotly_dark", title="Missing Values by Column")
            fig.update_layout(**plotly_theme())
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(miss, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(2)

# ════════════════════════════════════════════════════════════════════════════════
# STEP 3 — DATA ENGINEERING & CLEANING
# ════════════════════════════════════════════════════════════════════════════════
def step_data_engineering():
    df = st.session_state.df
    target = st.session_state.target_col
    feats = st.session_state.feature_cols

    if df is None:
        status("⚠️ Please complete Step 1 first.", "warning"); nav_buttons(3); return

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("🔧", "Data Engineering & Cleaning", "Step 3", "badge-amber")

    work_df = df[feats + ([target] if target and target not in feats else [])].copy()
    num_cols = work_df.select_dtypes(include=np.number).columns.tolist()
    if target in num_cols: num_cols_feat = [c for c in num_cols if c != target]
    else: num_cols_feat = num_cols

    # ── MISSING VALUE IMPUTATION ──
    with st.expander("🔄 Missing Value Imputation", expanded=True):
        miss_count = work_df[num_cols_feat].isnull().sum().sum()
        if miss_count == 0:
            status("✅ No missing values in numeric feature columns!", "success")
        else:
            status(f"⚠️ Found {miss_count} missing values in numeric features.", "warning")
        impute_method = st.radio("Imputation Method", ["Mean", "Median", "Mode", "Drop Rows"],
                                 horizontal=True, key="impute_method")
        if st.button("Apply Imputation", key="apply_impute"):
            if impute_method == "Mean":
                work_df[num_cols_feat] = work_df[num_cols_feat].fillna(work_df[num_cols_feat].mean())
            elif impute_method == "Median":
                work_df[num_cols_feat] = work_df[num_cols_feat].fillna(work_df[num_cols_feat].median())
            elif impute_method == "Mode":
                work_df[num_cols_feat] = work_df[num_cols_feat].fillna(work_df[num_cols_feat].mode().iloc[0])
            else:
                work_df = work_df.dropna(subset=num_cols_feat)
            st.session_state.df = work_df.copy()
            status(f"✅ Imputation applied using {impute_method}.", "success")
            st.rerun()

    # ── BIOLOGICALLY IMPOSSIBLE ZEROS ──
    with st.expander("🚫 Handle Biologically Impossible Zeros"):
        zero_feats = st.multiselect("Select columns where 0 is impossible", num_cols_feat, key="zero_cols")
        if zero_feats:
            zero_counts = {c: (work_df[c]==0).sum() for c in zero_feats}
            for c,cnt in zero_counts.items():
                st.markdown(f'<div class="info-pill">Column <strong>{c}</strong>: <strong>{cnt}</strong> zeros</div>', unsafe_allow_html=True)
            fill = st.radio("Replace zeros with", ["Mean", "Median", "NaN (then impute)"], horizontal=True, key="zero_fill")
            if st.button("Replace Zeros", key="replace_zeros"):
                for c in zero_feats:
                    if fill == "Mean":
                        work_df.loc[work_df[c]==0, c] = work_df[c].replace(0, np.nan).mean()
                    elif fill == "Median":
                        work_df.loc[work_df[c]==0, c] = work_df[c].replace(0, np.nan).median()
                    else:
                        work_df[c] = work_df[c].replace(0, np.nan)
                st.session_state.df = work_df.copy()
                status(f"✅ Zeros replaced in {zero_feats}.", "success")
                st.rerun()

    # ── OUTLIER DETECTION ──
    with st.expander("🔴 Outlier Detection & Removal", expanded=True):
        oc1, oc2 = st.columns([2,1])
        with oc1:
            method = st.selectbox("Detection Method", ["IQR", "Isolation Forest", "DBSCAN", "OPTICS"], key="outlier_method")
        with oc2:
            feat_for_outlier = st.selectbox("Feature(s) to analyse", num_cols_feat, key="outlier_feat")

        outlier_mask = None

        if method == "IQR":
            Q1 = work_df[num_cols_feat].quantile(0.25)
            Q3 = work_df[num_cols_feat].quantile(0.75)
            IQR = Q3 - Q1
            outlier_mask = ((work_df[num_cols_feat] < Q1 - 1.5*IQR) | (work_df[num_cols_feat] > Q3 + 1.5*IQR)).any(axis=1)

        elif method == "Isolation Forest":
            cont = st.slider("Contamination", 0.01, 0.5, 0.1, 0.01, key="iso_cont")
            clf = IsolationForest(contamination=cont, random_state=42)
            preds = clf.fit_predict(work_df[num_cols_feat].dropna())
            outlier_mask = pd.Series(preds == -1, index=work_df[num_cols_feat].dropna().index)
            outlier_mask = outlier_mask.reindex(work_df.index, fill_value=False)

        elif method == "DBSCAN":
            eps = st.slider("Epsilon (eps)", 0.1, 5.0, 0.5, 0.1, key="dbscan_eps")
            min_s = st.slider("Min Samples", 1, 20, 5, key="dbscan_min")
            data = StandardScaler().fit_transform(work_df[num_cols_feat].dropna())
            labels = DBSCAN(eps=eps, min_samples=min_s).fit_predict(data)
            idx = work_df[num_cols_feat].dropna().index
            outlier_mask = pd.Series(labels == -1, index=idx).reindex(work_df.index, fill_value=False)

        elif method == "OPTICS":
            min_s = st.slider("Min Samples (OPTICS)", 2, 30, 5, key="optics_min")
            data = StandardScaler().fit_transform(work_df[num_cols_feat].dropna())
            labels = OPTICS(min_samples=min_s).fit_predict(data)
            idx = work_df[num_cols_feat].dropna().index
            outlier_mask = pd.Series(labels == -1, index=idx).reindex(work_df.index, fill_value=False)

        if outlier_mask is not None:
            n_out = outlier_mask.sum()
            st.markdown(f"<br>", unsafe_allow_html=True)
            metric_row([
                ("Total Rows", f"{len(work_df):,}"),
                ("Outliers Found", f"{n_out}"),
                ("Outlier %", f"{n_out/len(work_df)*100:.1f}%"),
                ("Clean Rows", f"{len(work_df)-n_out:,}"),
            ])

            # Visualise outliers on selected feature
            fig = go.Figure()
            fig.add_trace(go.Box(y=work_df[~outlier_mask][feat_for_outlier], name="Inliers",
                                  marker_color='#6366f1', fillcolor='rgba(99,102,241,0.3)'))
            fig.add_trace(go.Box(y=work_df[outlier_mask][feat_for_outlier], name="Outliers",
                                  marker_color='#ef4444', fillcolor='rgba(239,68,68,0.3)'))
            fig.update_layout(title=f"Outlier Visualisation: {feat_for_outlier} ({method})",
                              **plotly_theme())
            st.plotly_chart(fig, use_container_width=True)

            if n_out > 0:
                status(f"⚠️ Found **{n_out} outliers** ({n_out/len(work_df)*100:.1f}%). Do you want to remove them?", "warning")
                if st.button(f"🗑️ Remove {n_out} Outliers", key="remove_outliers"):
                    work_df = work_df[~outlier_mask].reset_index(drop=True)
                    st.session_state.df = work_df.copy()
                    status(f"✅ Removed {n_out} outliers. Dataset now has {len(work_df)} rows.", "success")
                    st.rerun()
            else:
                status("✅ No outliers detected with current settings.", "success")

    # ── ENCODING ──
    with st.expander("🔤 Categorical Encoding"):
        cat_cols = work_df.select_dtypes(exclude=np.number).columns.tolist()
        if target in cat_cols: cat_cols_feat = [c for c in cat_cols if c != target]
        else: cat_cols_feat = cat_cols
        if not cat_cols_feat:
            status("✅ No categorical features to encode.", "success")
        else:
            enc_method = st.radio("Encoding", ["Label Encoding", "One-Hot Encoding"], horizontal=True, key="enc_method")
            enc_cols = st.multiselect("Columns to encode", cat_cols_feat, default=cat_cols_feat, key="enc_cols")
            if st.button("Apply Encoding", key="apply_enc"):
                if enc_method == "Label Encoding":
                    le = LabelEncoder()
                    for c in enc_cols:
                        work_df[c] = le.fit_transform(work_df[c].astype(str))
                else:
                    work_df = pd.get_dummies(work_df, columns=enc_cols, drop_first=True)
                st.session_state.df = work_df.copy()
                # Update feature columns
                new_feats = [c for c in work_df.columns if c != target]
                st.session_state.feature_cols = new_feats
                status(f"✅ Encoding applied ({enc_method}).", "success")
                st.rerun()

    # Save cleaned
    st.session_state.cleaned_df = st.session_state.df.copy()
    st.markdown(f'<div class="status-success">✅ Data Engineering complete — Shape: {st.session_state.df.shape}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(3)

# ════════════════════════════════════════════════════════════════════════════════
# STEP 4 — FEATURE SELECTION
# ════════════════════════════════════════════════════════════════════════════════
def step_feature_selection():
    df = st.session_state.df
    target = st.session_state.target_col
    feats = st.session_state.feature_cols

    if df is None:
        status("⚠️ Complete data loading first.", "warning"); nav_buttons(4); return

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("⚡", "Feature Selection", "Step 4", "badge-green")

    num_df = df[feats].select_dtypes(include=np.number)
    final_feats = list(num_df.columns)
    work_X = num_df.copy()
    work_y = df[target].copy()

    # Encode target if categorical
    if work_y.dtype == object or str(work_y.dtype) == 'category':
        le = LabelEncoder()
        work_y = pd.Series(le.fit_transform(work_y.astype(str)), index=work_y.index)

    method = st.selectbox("Feature Selection Method",
                          ["Manual Selection", "Variance Threshold", "Correlation with Target", "Mutual Information (vs Target)"],
                          key="fs_method")

    if method == "Manual Selection":
        chosen = st.multiselect("Select features to keep", final_feats, default=final_feats, key="fs_manual")
        if chosen:
            st.session_state.selected_features = chosen
            status(f"✅ {len(chosen)} features selected manually.", "success")

    elif method == "Variance Threshold":
        thresh = st.slider("Variance Threshold", 0.0, 1.0, 0.01, 0.01, key="var_thresh")
        sel = VarianceThreshold(threshold=thresh)
        sel.fit(work_X.dropna())
        mask = sel.get_support()
        chosen = [c for c, m in zip(final_feats, mask) if m]
        removed = [c for c, m in zip(final_feats, mask) if not m]
        metric_row([("Kept", str(len(chosen))), ("Removed", str(len(removed)))])
        if removed:
            status(f"ℹ️ Removed low-variance features: {', '.join(removed)}", "info")
        if chosen:
            # Variance bar
            variances = work_X.dropna().var()
            fig = px.bar(x=variances.index, y=variances.values, color=variances.values,
                          color_continuous_scale=[[0,'#4c1d95'],[1,'#818cf8']],
                          title="Feature Variances", template="plotly_dark",
                          labels={"x":"Feature","y":"Variance"})
            fig.add_hline(y=thresh, line_dash='dash', line_color='#f59e0b', annotation_text=f"Threshold={thresh}")
            fig.update_layout(**plotly_theme())
            st.plotly_chart(fig, use_container_width=True)
        st.session_state.selected_features = chosen

    elif method == "Correlation with Target":
        corr_thresh = st.slider("Min |correlation| with target", 0.0, 1.0, 0.1, 0.01, key="corr_thresh")
        corrs = work_X.corrwith(work_y.loc[work_X.index]).abs().sort_values(ascending=False)
        chosen = corrs[corrs >= corr_thresh].index.tolist()
        fig = px.bar(x=corrs.index, y=corrs.values, color=corrs.values,
                      color_continuous_scale=[[0,'#4c1d95'],[1,'#06b6d4']],
                      title=f"Feature Correlation with Target ({target})", template="plotly_dark",
                      labels={"x":"Feature","y":"|Correlation|"})
        fig.add_hline(y=corr_thresh, line_dash='dash', line_color='#f59e0b', annotation_text=f"Threshold={corr_thresh}")
        fig.update_layout(**plotly_theme())
        st.plotly_chart(fig, use_container_width=True)
        status(f"✅ {len(chosen)} features pass correlation threshold.", "success")
        st.session_state.selected_features = chosen

    elif method == "Mutual Information (vs Target)":
        n_top = st.slider("Top N features", 1, len(final_feats), min(10, len(final_feats)), key="mi_top")
        combined = work_X.join(work_y.rename('__target__')).dropna()
        Xcl = combined.drop("__target__", axis=1)
        ycl = combined["__target__"]
        pt = st.session_state.problem_type
        if pt == "Classification":
            mi = mutual_info_classif(Xcl, ycl, random_state=42)
        else:
            mi = mutual_info_regression(Xcl, ycl, random_state=42)
        mi_df = pd.DataFrame({"Feature": Xcl.columns, "MI Score": mi}).sort_values("MI Score", ascending=True)
        mi_df = mi_df.tail(n_top)
        fig = px.bar(mi_df, x="MI Score", y="Feature", orientation='h', color="MI Score",
                      color_continuous_scale=[[0,'#4c1d95'],[1,'#c084fc']],
                      title="Mutual Information Scores", template="plotly_dark")
        fig.update_layout(**plotly_theme())
        st.plotly_chart(fig, use_container_width=True)
        chosen = mi_df["Feature"].tolist()
        status(f"✅ Top {len(chosen)} features selected by Mutual Information.", "success")
        st.session_state.selected_features = chosen

    if st.session_state.selected_features:
        st.markdown(f'<div class="info-pill">✅ Selected Features: <strong>{", ".join(st.session_state.selected_features)}</strong></div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(4, can_proceed=bool(st.session_state.selected_features))

# ════════════════════════════════════════════════════════════════════════════════
# STEP 5 — DATA SPLIT
# ════════════════════════════════════════════════════════════════════════════════
def step_data_split():
    df = st.session_state.df
    target = st.session_state.target_col
    sel_feats = st.session_state.selected_features

    if df is None or not sel_feats:
        status("⚠️ Complete feature selection first.", "warning"); nav_buttons(5); return

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("✂️", "Data Split", "Step 5", "badge-green")

    X = df[sel_feats].select_dtypes(include=np.number).dropna()
    y = df[target].loc[X.index]

    if y.dtype == object or str(y.dtype) == 'category':
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), index=y.index)

    col1, col2, col3 = st.columns(3)
    with col1: test_size = st.slider("Test Size %", 10, 40, 20, key="test_size") / 100
    with col2: random_state = st.number_input("Random State", 0, 999, 42, key="random_state")
    with col3: stratify = st.checkbox("Stratify (Classification)", value=(st.session_state.problem_type=="Classification"), key="stratify")

    strat_y = y if (stratify and st.session_state.problem_type == "Classification") else None

    if st.button("✂️ Perform Split", key="do_split"):
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=int(random_state), stratify=strat_y)
        X_tr = StandardScaler().fit_transform(X_tr)
        scaler2 = StandardScaler()
        scaler2.fit(X_te)
        X_te = scaler2.transform(X_te)
        st.session_state.X_train, st.session_state.X_test = X_tr, X_te
        st.session_state.y_train, st.session_state.y_test = y_tr.values, y_te.values
        status("✅ Data split and scaled successfully!", "success")

    if st.session_state.X_train is not None:
        tr = len(st.session_state.X_train)
        te = len(st.session_state.X_test)
        total = tr + te
        metric_row([
            ("Train Samples", f"{tr:,}"),
            ("Test Samples", f"{te:,}"),
            ("Train %", f"{tr/total*100:.1f}%"),
            ("Test %", f"{te/total*100:.1f}%"),
            ("Features", f"{st.session_state.X_train.shape[1]}"),
        ])
        # Visual split bar
        fig = go.Figure(go.Bar(
            x=[tr, te], y=["Dataset","Dataset"],
            orientation='h', name="",
            marker=dict(color=['rgba(99,102,241,0.8)','rgba(16,185,129,0.8)']),
        ))
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=["Train","Test"], y=[tr, te],
                               marker=dict(color=['#6366f1','#10b981']),
                               text=[f"{tr:,}<br>({tr/total*100:.1f}%)", f"{te:,}<br>({te/total*100:.1f}%)"],
                               textposition='auto'))
        fig2.update_layout(title="Train / Test Distribution", **plotly_theme())
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(5, can_proceed=st.session_state.X_train is not None)

# ════════════════════════════════════════════════════════════════════════════════
# STEP 6 — MODEL SELECTION
# ════════════════════════════════════════════════════════════════════════════════
def step_model_selection():
    pt = st.session_state.problem_type

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("🤖", "Model Selection", "Step 6", "badge-purple")

    cls_models = {
        "Logistic Regression": "A linear, interpretable classifier ideal for binary/multiclass tasks.",
        "SVM (Support Vector Machine)": "Powerful classifier with kernel tricks for non-linear boundaries.",
        "Random Forest (Classifier)": "Ensemble of decision trees with high accuracy and feature importance.",
        "K-Nearest Neighbors": "Instance-based learning using proximity.",
    }
    reg_models = {
        "Linear Regression": "Classic regression for continuous outputs with linear relationships.",
        "SVR (Support Vector Regression)": "SVM applied to regression with configurable kernels.",
        "Random Forest (Regressor)": "Ensemble regression with robustness to overfitting.",
        "K-Nearest Neighbors (Regressor)": "Regression using neighbor proximity.",
    }
    models_map = cls_models if pt == "Classification" else reg_models

    st.markdown('<p style="color:#94a3b8;margin-bottom:1.2rem;">Select the algorithm you want to train. Configure its hyperparameters below.</p>', unsafe_allow_html=True)

    model_name = st.selectbox("🤖 Choose Algorithm", list(models_map.keys()), key="model_sel_name")
    st.session_state.model_name = model_name
    st.markdown(f'<div class="status-info">ℹ️ {models_map[model_name]}</div>', unsafe_allow_html=True)

    # Model params
    params = {}
    if "SVM" in model_name or "SVR" in model_name:
        c1, c2 = st.columns(2)
        with c1: params['kernel'] = st.selectbox("Kernel", ["rbf","linear","poly","sigmoid"], key="svm_kernel")
        with c2: params['C'] = st.slider("Regularisation C", 0.01, 100.0, 1.0, key="svm_c")
        if params['kernel'] == 'poly':
            params['degree'] = st.slider("Polynomial Degree", 2, 6, 3, key="svm_deg")
    elif "Random Forest" in model_name:
        c1, c2, c3 = st.columns(3)
        with c1: params['n_estimators'] = st.slider("n_estimators", 10, 500, 100, key="rf_n")
        with c2: params['max_depth'] = st.selectbox("max_depth", [None,3,5,10,20,30], key="rf_depth")
        with c3: params['min_samples_split'] = st.slider("min_samples_split", 2, 20, 2, key="rf_mss")
    elif "Linear Regression" in model_name:
        params['fit_intercept'] = st.checkbox("Fit Intercept", value=True, key="lr_int")
    elif "Logistic" in model_name:
        c1, c2 = st.columns(2)
        with c1: params['C'] = st.slider("Regularisation C", 0.01, 100.0, 1.0, key="logr_c")
        with c2: params['max_iter'] = st.number_input("Max Iterations", 100, 5000, 1000, key="logr_iter")
    elif "K-Nearest" in model_name:
        c1, c2 = st.columns(2)
        with c1: params['n_neighbors'] = st.slider("K Neighbors", 1, 30, 5, key="knn_k")
        with c2: params['weights'] = st.selectbox("Weights", ["uniform","distance"], key="knn_w")

    st.session_state._model_params = params

    # Build model
    def build_model():
        nm = model_name
        p = params
        pt = st.session_state.problem_type
        if "Logistic" in nm:
            return LogisticRegression(**p, random_state=42)
        elif "Linear Regression" in nm:
            return LinearRegression(**p)
        elif "SVM" in nm and pt == "Classification":
            return SVC(**p, random_state=42, probability=True)
        elif "SVR" in nm:
            return SVR(**p)
        elif "Random Forest" in nm and pt == "Classification":
            return RandomForestClassifier(**p, random_state=42)
        elif "Random Forest" in nm:
            return RandomForestRegressor(**p, random_state=42)
        elif "K-Nearest" in nm and pt == "Classification":
            from sklearn.neighbors import KNeighborsClassifier
            return KNeighborsClassifier(**p)
        else:
            from sklearn.neighbors import KNeighborsRegressor
            return KNeighborsRegressor(**p)

    if st.button("✅ Confirm Model Selection", key="confirm_model"):
        st.session_state.model = build_model()
        status(f"✅ Model configured: **{model_name}**", "success")

    if st.session_state.model is not None:
        status(f"✅ Ready: **{model_name}** — Parameters: {params}", "success")

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(6, can_proceed=st.session_state.model is not None)

# ════════════════════════════════════════════════════════════════════════════════
# STEP 7 — TRAINING & K-FOLD
# ════════════════════════════════════════════════════════════════════════════════
def step_training():
    if st.session_state.X_train is None or st.session_state.model is None:
        status("⚠️ Complete Steps 5 & 6 first.", "warning"); nav_buttons(7); return

    X_tr = st.session_state.X_train
    y_tr = st.session_state.y_train
    X_te = st.session_state.X_test
    y_te = st.session_state.y_test

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("🏋️", "Model Training & K-Fold Validation", "Step 7", "badge-purple")

    c1, c2 = st.columns(2)
    with c1:
        k = st.number_input("Number of Folds (K)", 2, 20, 5, key="kfold_k")
    with c2:
        shuffle_kf = st.checkbox("Shuffle Folds", value=True, key="kf_shuffle")

    if st.button("🚀 Train & Validate", key="do_train"):
        with st.spinner("Training model and performing K-Fold validation..."):
            pt = st.session_state.problem_type
            model = st.session_state.model

            kf = KFold(n_splits=int(k), shuffle=shuffle_kf, random_state=42)
            scoring = 'accuracy' if pt == "Classification" else 'r2'
            cv_scores = cross_val_score(model, X_tr, y_tr, cv=kf, scoring=scoring)

            # Full train
            model.fit(X_tr, y_tr)
            st.session_state.model = model
            st.session_state.kfold_results = {"scores": cv_scores, "k": int(k), "scoring": scoring}

            # Test predictions
            y_pred = model.predict(X_te)
            st.session_state.test_results = {"y_pred": y_pred, "y_true": y_te}
            status("✅ Training complete!", "success")

    if st.session_state.kfold_results:
        res = st.session_state.kfold_results
        scores = res["scores"]
        scoring = res["scoring"]
        k_val = res["k"]
        label = "Accuracy" if scoring == "accuracy" else "R² Score"

        st.markdown("---")
        metric_row([
            (f"Mean {label}", f"{scores.mean():.4f}"),
            (f"Std {label}", f"{scores.std():.4f}"),
            ("Min Fold", f"{scores.min():.4f}"),
            ("Max Fold", f"{scores.max():.4f}"),
            ("Folds", f"{k_val}"),
        ])

        # K-fold fold-by-fold chart
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=[f"Fold {i+1}" for i in range(len(scores))],
            y=scores,
            marker=dict(color=scores, colorscale=[[0,'#4c1d95'],[0.5,'#6366f1'],[1,'#22d3ee']],
                        showscale=True),
            text=[f"{s:.4f}" for s in scores], textposition='outside',
        ))
        fig.add_hline(y=scores.mean(), line_dash='dash', line_color='#f59e0b',
                      annotation_text=f"Mean: {scores.mean():.4f}")
        fig.update_layout(title=f"K-Fold Cross-Validation ({k_val} Folds) — {label}",
                          yaxis_title=label, **plotly_theme())
        st.plotly_chart(fig, use_container_width=True)

        # Distribution of scores
        fig2 = go.Figure()
        fig2.add_trace(go.Violin(y=scores, box_visible=True, meanline_visible=True,
                                  fillcolor='rgba(99,102,241,0.3)', line_color='#818cf8',
                                  name="CV Scores"))
        fig2.update_layout(title="Score Distribution Across Folds", **plotly_theme())
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(7, can_proceed=st.session_state.kfold_results is not None)

# ════════════════════════════════════════════════════════════════════════════════
# STEP 8 — PERFORMANCE METRICS
# ════════════════════════════════════════════════════════════════════════════════
def step_performance():
    if st.session_state.test_results is None:
        status("⚠️ Train the model first (Step 7).", "warning"); nav_buttons(8); return

    y_pred = st.session_state.test_results["y_pred"]
    y_true = st.session_state.test_results["y_true"]
    X_tr = st.session_state.X_train
    y_tr = st.session_state.y_train
    model = st.session_state.model
    pt = st.session_state.problem_type

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("📊", "Performance Metrics & Diagnostics", "Step 8", "badge-cyan")

    if pt == "Classification":
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        train_acc = accuracy_score(y_tr, model.predict(X_tr))

        metric_row([
            ("Test Accuracy", f"{acc:.4f}"),
            ("Train Accuracy", f"{train_acc:.4f}"),
            ("F1-Score (w)", f"{f1:.4f}"),
            ("Precision (w)", f"{prec:.4f}"),
            ("Recall (w)", f"{rec:.4f}"),
        ])

        # Overfitting check
        gap = train_acc - acc
        if gap > 0.15:
            status(f"⚠️ **Possible Overfitting** — Train-Test accuracy gap: {gap:.4f} ({gap*100:.1f}%)", "warning")
        elif acc < 0.6:
            status(f"⚠️ **Possible Underfitting** — Test accuracy is low: {acc:.4f}", "warning")
        else:
            status(f"✅ Model generalises well — Train: {train_acc:.4f} | Test: {acc:.4f} | Gap: {gap:.4f}", "success")

        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        labels = sorted(list(set(np.concatenate([y_true, y_pred]))))
        fig = px.imshow(cm, text_auto=True, x=[str(l) for l in labels], y=[str(l) for l in labels],
                         color_continuous_scale=[[0,'#1e1b4b'],[0.5,'#6366f1'],[1,'#22d3ee']],
                         template="plotly_dark", title="Confusion Matrix")
        fig.update_layout(**plotly_theme())
        st.plotly_chart(fig, use_container_width=True)

        # Classification report
        cr = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        cr_df = pd.DataFrame(cr).T.drop(['accuracy','macro avg','weighted avg'], errors='ignore')
        cr_df = cr_df[['precision','recall','f1-score','support']].astype(float)
        st.markdown("**Per-Class Report**")
        st.dataframe(cr_df.style.background_gradient(cmap='PuBu'), use_container_width=True)

        # Train vs Test score comparison
        kfr = st.session_state.kfold_results
        if kfr:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=["Train", "Cross-Val (mean)", "Test"],
                                       y=[train_acc, kfr["scores"].mean(), acc],
                                       mode='lines+markers+text',
                                       text=[f"{v:.4f}" for v in [train_acc, kfr["scores"].mean(), acc]],
                                       textposition='top center',
                                       line=dict(color='#818cf8', width=3),
                                       marker=dict(size=12, color=['#6366f1','#f59e0b','#10b981'])))
            fig2.add_hrect(y0=max(0, train_acc-0.15), y1=train_acc, fillcolor='rgba(239,68,68,0.06)',
                           annotation_text="Potential overfit zone", annotation_position="right")
            fig2.update_layout(title="Bias-Variance Diagnostic", yaxis_title="Score", **plotly_theme())
            st.plotly_chart(fig2, use_container_width=True)

        # Feature importance (tree models)
        if hasattr(model, 'feature_importances_'):
            fi = pd.DataFrame({"Feature": st.session_state.selected_features,
                                "Importance": model.feature_importances_}).sort_values("Importance", ascending=True)
            fig3 = px.bar(fi, x="Importance", y="Feature", orientation='h', color="Importance",
                           color_continuous_scale=[[0,'#4c1d95'],[1,'#06b6d4']],
                           title="Feature Importances", template="plotly_dark")
            fig3.update_layout(**plotly_theme())
            st.plotly_chart(fig3, use_container_width=True)

    else:  # Regression
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        train_r2 = r2_score(y_tr, model.predict(X_tr))

        metric_row([
            ("Test R²", f"{r2:.4f}"),
            ("Train R²", f"{train_r2:.4f}"),
            ("RMSE", f"{rmse:.4f}"),
            ("MAE", f"{mae:.4f}"),
            ("MSE", f"{mse:.4f}"),
        ])

        gap = train_r2 - r2
        if gap > 0.2:
            status(f"⚠️ **Possible Overfitting** — R² gap: {gap:.4f}", "warning")
        elif r2 < 0.3:
            status(f"⚠️ **Possible Underfitting** — Test R²: {r2:.4f}", "warning")
        else:
            status(f"✅ Good generalisation — Train R²: {train_r2:.4f} | Test R²: {r2:.4f}", "success")

        # Actual vs Predicted
        fig = px.scatter(x=y_true, y=y_pred, opacity=0.6,
                          labels={"x":"Actual","y":"Predicted"},
                          title="Actual vs Predicted", template="plotly_dark",
                          color_discrete_sequence=["#818cf8"])
        mn = min(y_true.min(), y_pred.min()); mx = max(y_true.max(), y_pred.max())
        fig.add_shape(type='line', x0=mn, x1=mx, y0=mn, y1=mx, line=dict(color='#f59e0b', dash='dash'))
        fig.update_layout(**plotly_theme())
        st.plotly_chart(fig, use_container_width=True)

        # Residuals
        residuals = y_true - y_pred
        fig2 = px.scatter(x=y_pred, y=residuals, opacity=0.6,
                           labels={"x":"Predicted","y":"Residuals"},
                           title="Residual Plot", template="plotly_dark",
                           color_discrete_sequence=["#c084fc"])
        fig2.add_hline(y=0, line_dash='dash', line_color='#f59e0b')
        fig2.update_layout(**plotly_theme())
        st.plotly_chart(fig2, use_container_width=True)

        # Residual distribution
        fig3 = px.histogram(x=residuals, nbins=40, template="plotly_dark",
                             color_discrete_sequence=["#6366f1"], title="Residual Distribution")
        fig3.update_layout(**plotly_theme())
        st.plotly_chart(fig3, use_container_width=True)

        if hasattr(model, 'feature_importances_'):
            fi = pd.DataFrame({"Feature": st.session_state.selected_features,
                                "Importance": model.feature_importances_}).sort_values("Importance", ascending=True)
            fig4 = px.bar(fi, x="Importance", y="Feature", orientation='h', color="Importance",
                           color_continuous_scale=[[0,'#4c1d95'],[1,'#06b6d4']],
                           title="Feature Importances", template="plotly_dark")
            fig4.update_layout(**plotly_theme())
            st.plotly_chart(fig4, use_container_width=True)

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(8)

# ════════════════════════════════════════════════════════════════════════════════
# STEP 9 — HYPERPARAMETER TUNING
# ════════════════════════════════════════════════════════════════════════════════
def step_hypertuning():
    if st.session_state.X_train is None or st.session_state.model_name is None:
        status("⚠️ Complete training first.", "warning"); nav_buttons(9); return

    X_tr = st.session_state.X_train
    y_tr = st.session_state.y_train
    model_name = st.session_state.model_name
    pt = st.session_state.problem_type

    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    section("🎛️", "Hyperparameter Tuning", "Step 9", "badge-amber")

    st.markdown('<p style="color:#94a3b8;">Optimise your model by searching over a hyperparameter space using GridSearch or RandomSearch.</p>', unsafe_allow_html=True)

    search_method = st.radio("Search Strategy", ["Grid Search", "Random Search"], horizontal=True, key="hp_search")

    # Define param grids per model
    PARAM_GRIDS = {}
    if "Logistic" in model_name:
        PARAM_GRIDS = {"C": [0.01, 0.1, 1, 10, 100], "max_iter": [200, 500, 1000]}
        base_model = LogisticRegression(random_state=42)
    elif "Linear Regression" in model_name:
        PARAM_GRIDS = {"fit_intercept": [True, False]}
        base_model = LinearRegression()
    elif "SVM" in model_name and pt == "Classification":
        PARAM_GRIDS = {"C": [0.1, 1, 10, 50], "kernel": ["rbf","linear","poly"], "gamma": ["scale","auto"]}
        base_model = SVC(probability=True, random_state=42)
    elif "SVR" in model_name:
        PARAM_GRIDS = {"C": [0.1, 1, 10, 50], "kernel": ["rbf","linear"], "gamma": ["scale","auto"]}
        base_model = SVR()
    elif "Random Forest" in model_name and pt == "Classification":
        PARAM_GRIDS = {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10, 20], "min_samples_split": [2, 5, 10]}
        base_model = RandomForestClassifier(random_state=42)
    elif "Random Forest" in model_name:
        PARAM_GRIDS = {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10, 20], "min_samples_split": [2, 5, 10]}
        base_model = RandomForestRegressor(random_state=42)
    elif "K-Nearest" in model_name and pt == "Classification":
        from sklearn.neighbors import KNeighborsClassifier
        PARAM_GRIDS = {"n_neighbors": [3, 5, 7, 9, 11, 15], "weights": ["uniform","distance"]}
        base_model = KNeighborsClassifier()
    else:
        from sklearn.neighbors import KNeighborsRegressor
        PARAM_GRIDS = {"n_neighbors": [3, 5, 7, 9, 11, 15], "weights": ["uniform","distance"]}
        base_model = KNeighborsRegressor()

    st.markdown("**Parameter Search Space:**")
    for k, v in PARAM_GRIDS.items():
        st.markdown(f'<span class="badge badge-purple">{k}</span> → `{v}`', unsafe_allow_html=True)

    cv_k = st.number_input("Cross-Validation Folds", 2, 10, 5, key="hp_cv")
    if search_method == "Random Search":
        n_iter = st.slider("Number of Random Iterations", 5, 50, 20, key="hp_n_iter")
    scoring = 'accuracy' if pt == "Classification" else 'r2'

    if st.button("🔍 Start Hyperparameter Search", key="run_hp"):
        with st.spinner(f"Running {search_method}... this may take a moment"):
            if search_method == "Grid Search":
                search = GridSearchCV(base_model, PARAM_GRIDS, cv=int(cv_k), scoring=scoring, n_jobs=-1)
            else:
                search = RandomizedSearchCV(base_model, PARAM_GRIDS, n_iter=int(n_iter),
                                             cv=int(cv_k), scoring=scoring, random_state=42, n_jobs=-1)
            search.fit(X_tr, y_tr)
            st.session_state.best_params = {
                "params": search.best_params_,
                "score": search.best_score_,
                "cv_results": search.cv_results_,
                "estimator": search.best_estimator_,
            }
        status(f"✅ Search complete! Best CV score: **{search.best_score_:.4f}**", "success")

    if st.session_state.best_params:
        bp = st.session_state.best_params
        st.markdown("---")
        section("🏆", "Best Result", None)
        metric_row([("Best CV Score", f"{bp['score']:.4f}"), ("Method", search_method)])

        st.markdown("**Best Parameters Found:**")
        for k, v in bp["params"].items():
            st.markdown(f'<span class="badge badge-green">{k}</span> = `{v}`<br>', unsafe_allow_html=True)

        # CV results plot
        results_df = pd.DataFrame(bp["cv_results"])
        numeric_params = [p for p in bp["params"].keys() if results_df.get(f"param_{p}", pd.Series()).dtype in [np.float64, np.int64, float, int]]

        fig = px.scatter(
            results_df, x=list(range(len(results_df))),
            y="mean_test_score", error_y="std_test_score",
            color="mean_test_score",
            color_continuous_scale=[[0,'#4c1d95'],[0.5,'#6366f1'],[1,'#22d3ee']],
            template="plotly_dark",
            title=f"Parameter Combinations — {scoring.upper()} Score",
            labels={"x":"Combination #", "y":f"Mean CV {scoring}"}
        )
        fig.update_layout(**plotly_theme())
        st.plotly_chart(fig, use_container_width=True)

        # Compare before vs after tuning
        kfr = st.session_state.kfold_results
        if kfr:
            before = kfr["scores"].mean()
            after = bp["score"]
            delta = after - before
            fig2 = go.Figure()
            fig2.add_trace(go.Bar(
                x=["Before Tuning", "After Tuning"],
                y=[before, after],
                marker=dict(color=['#6366f1','#10b981' if delta >= 0 else '#ef4444']),
                text=[f"{before:.4f}", f"{after:.4f}"],
                textposition='outside',
            ))
            fig2.update_layout(title=f"Performance Impact of Tuning (Δ {delta:+.4f})",
                               yaxis_title=f"{scoring} Score", **plotly_theme())
            st.plotly_chart(fig2, use_container_width=True)
            if delta >= 0:
                status(f"✅ Tuning improved performance by **{delta:+.4f}** ({delta*100:+.2f}%)", "success")
            else:
                status(f"⚠️ Tuning did not improve. Original model may already be near-optimal.", "warning")

        # Apply best model
        if st.button("✅ Apply Best Model", key="apply_best"):
            best_model = bp["estimator"]
            best_model.fit(X_tr, y_tr)
            y_pred_new = best_model.predict(st.session_state.X_test)
            st.session_state.model = best_model
            st.session_state.test_results = {"y_pred": y_pred_new, "y_true": st.session_state.y_test}
            status("✅ Best model applied! Go to Step 8 to see updated performance metrics.", "success")

    st.markdown('</div>', unsafe_allow_html=True)
    nav_buttons(9, back=True, next_label="🔄 Restart Pipeline")

# ════════════════════════════════════════════════════════════════════════════════
# MAIN RENDER
# ════════════════════════════════════════════════════════════════════════════════
# HERO HEADER
st.markdown("""
<div class="hero-header">
  <div class="hero-title">🧠 <span class="accent">ML Pipeline</span> Studio</div>
  <div class="hero-sub">End-to-end Machine Learning pipeline &nbsp;·&nbsp; Classification &amp; Regression &nbsp;·&nbsp; Interactive &amp; Explainable</div>
</div>
""", unsafe_allow_html=True)

# PIPELINE BAR
render_pipeline_bar()

# STEP ROUTER
step = st.session_state.current_step
if   step == 0: step_problem_type()
elif step == 1: step_input_data()
elif step == 2: step_eda()
elif step == 3: step_data_engineering()
elif step == 4: step_feature_selection()
elif step == 5: step_data_split()
elif step == 6: step_model_selection()
elif step == 7: step_training()
elif step == 8: step_performance()
elif step == 9: step_hypertuning()