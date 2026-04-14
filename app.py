import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="ML Pipeline Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-primary: #0d0f1a;
    --bg-secondary: #131726;
    --bg-card: #1a1f35;
    --bg-card-hover: #1f2540;
    --accent-purple: #7c3aed;
    --accent-blue: #3b82f6;
    --accent-cyan: #06b6d4;
    --accent-pink: #ec4899;
    --accent-green: #10b981;
    --accent-orange: #f59e0b;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted: #475569;
    --border: #1e293b;
    --border-light: #2d3a5a;
    --gradient-1: linear-gradient(135deg, #7c3aed 0%, #3b82f6 100%);
    --gradient-2: linear-gradient(135deg, #06b6d4 0%, #10b981 100%);
    --gradient-3: linear-gradient(135deg, #ec4899 0%, #f59e0b 100%);
    --shadow: 0 8px 32px rgba(0,0,0,0.4);
    --shadow-sm: 0 4px 16px rgba(0,0,0,0.3);
    --radius: 16px;
    --radius-sm: 10px;
}

* { font-family: 'Inter', sans-serif !important; }
code, pre { font-family: 'JetBrains Mono', monospace !important; }

.stApp { background: var(--bg-primary) !important; color: var(--text-primary) !important; }
.block-container { padding: 1.5rem 2rem 4rem !important; max-width: 1400px !important; }

#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

.hero-banner {
    background: linear-gradient(135deg, #0f0c2e 0%, #1a0e3d 30%, #0e1a3d 70%, #0a1a2e 100%);
    border: 1px solid var(--border-light);
    border-radius: 24px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--shadow);
}
.hero-banner::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse at 30% 50%, rgba(124,58,237,0.18) 0%, transparent 60%),
                radial-gradient(ellipse at 70% 30%, rgba(59,130,246,0.14) 0%, transparent 60%);
    pointer-events: none;
}
.hero-title {
    font-size: 2.6rem; font-weight: 800; letter-spacing: -0.5px;
    background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin: 0 0 0.5rem;
}
.hero-sub { font-size: 1rem; color: var(--text-secondary); margin: 0; }
.hero-badge {
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(124,58,237,0.2); border: 1px solid rgba(124,58,237,0.5);
    border-radius: 50px; padding: 4px 14px; font-size: 0.75rem;
    color: #a78bfa; font-weight: 600; margin-bottom: 1rem;
    text-transform: uppercase; letter-spacing: 1px;
}

.pipeline-container {
    display: flex; align-items: stretch;
    gap: 0; margin: 1rem 0 2rem;
    overflow-x: auto; padding-bottom: 4px;
}
.pipeline-step {
    flex: 1; min-width: 110px;
    background: var(--bg-card);
    border: 1px solid var(--border);
    padding: 1rem 0.6rem;
    text-align: center; position: relative;
    cursor: pointer; transition: all 0.25s ease;
    clip-path: polygon(0% 0%, calc(100% - 16px) 0%, 100% 50%, calc(100% - 16px) 100%, 0% 100%, 16px 50%);
}
.pipeline-step:first-child { clip-path: polygon(0% 0%, calc(100% - 16px) 0%, 100% 50%, calc(100% - 16px) 100%, 0% 100%); border-radius: 8px 0 0 8px; }
.pipeline-step:last-child  { clip-path: polygon(0% 0%, 100% 0%, 100% 100%, 0% 100%, 16px 50%); border-radius: 0 8px 8px 0; }
.pipeline-step.active  { background: linear-gradient(135deg, rgba(124,58,237,0.35), rgba(59,130,246,0.35)); border-color: rgba(124,58,237,0.7); }
.pipeline-step.done    { background: linear-gradient(135deg, rgba(16,185,129,0.2), rgba(6,182,212,0.2)); border-color: rgba(16,185,129,0.5); }
.pipeline-step.locked  { opacity: 0.4; cursor: not-allowed; }
.pipeline-step:hover:not(.locked) { transform: translateY(-2px); }
.step-icon  { font-size: 1.4rem; margin-bottom: 4px; }
.step-label { font-size: 0.62rem; font-weight: 600; color: var(--text-secondary); text-transform: uppercase; letter-spacing: 0.5px; line-height: 1.2; }
.step-num   { font-size: 0.55rem; color: var(--text-muted); margin-bottom: 2px; }

.card {
    background: var(--bg-card);
    border: 1px solid var(--border-light);
    border-radius: var(--radius);
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    box-shadow: var(--shadow-sm);
    transition: border-color 0.2s;
}
.card:hover { border-color: rgba(124,58,237,0.4); }
.card-title {
    font-size: 1.05rem; font-weight: 700;
    color: var(--text-primary); margin-bottom: 1rem;
    display: flex; align-items: center; gap: 8px;
}

.metric-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
.metric-chip {
    background: var(--bg-secondary);
    border: 1px solid var(--border-light);
    border-radius: var(--radius-sm);
    padding: 0.9rem 1.2rem; flex: 1; min-width: 130px;
    position: relative; overflow: hidden;
}
.metric-chip::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
}
.metric-chip.purple::before { background: var(--gradient-1); }
.metric-chip.cyan::before   { background: var(--gradient-2); }
.metric-chip.pink::before   { background: var(--gradient-3); }
.metric-chip.green::before  { background: linear-gradient(90deg,#10b981,#34d399); }
.metric-chip.orange::before { background: linear-gradient(90deg,#f59e0b,#fbbf24); }
.metric-value { font-size: 1.5rem; font-weight: 800; color: var(--text-primary); }
.metric-label { font-size: 0.72rem; color: var(--text-secondary); font-weight: 500; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 2px; }

.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #3b82f6) !important;
    border: none !important; color: white !important;
    font-weight: 600 !important; border-radius: 10px !important;
    padding: 0.55rem 1.4rem !important; font-size: 0.88rem !important;
    transition: all 0.2s !important; box-shadow: 0 4px 14px rgba(124,58,237,0.4) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(124,58,237,0.55) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

.stSelectbox > div > div,
.stMultiSelect > div > div,
.stNumberInput > div > div > input,
.stTextInput > div > div > input {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 8px !important; color: var(--text-primary) !important;
}
.stSelectbox, .stMultiSelect, .stFileUploader, .stTextInput, .stNumberInput {
    min-width: 0 !important;
}
.stSelectbox label, .stMultiSelect label,
.stNumberInput label, .stTextInput label,
.stSlider label, .stRadio label, .stCheckbox label,
.stFileUploader label {
    color: var(--text-secondary) !important; font-size: 0.85rem !important;
    font-weight: 500 !important; white-space: normal !important;
    word-break: break-word !important;
}
.stMultiSelect [data-testid="stTag"], div[data-testid="stTag"] {
    white-space: normal !important;
    word-break: break-word !important;
    overflow-wrap: anywhere !important;
    max-width: 100% !important;
}
.stRadio > div { gap: 0.5rem !important; }
.stRadio > div > label {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 8px !important;
    padding: 0.5rem 1rem !important; cursor: pointer !important;
}
.stRadio > div > label:has(input:checked) {
    background: rgba(124,58,237,0.25) !important;
    border-color: #7c3aed !important;
    color: #a78bfa !important;
}

.stTabs > div > div > div > button {
    color: var(--text-secondary) !important; font-weight: 600 !important;
    border-radius: 8px 8px 0 0 !important; font-size: 0.85rem !important;
}
.stTabs > div > div > div > button[aria-selected="true"] {
    color: #a78bfa !important;
    background: rgba(124,58,237,0.15) !important;
    border-bottom: 2px solid #7c3aed !important;
}

.stDataFrame { border-radius: 12px !important; overflow: hidden !important; }

.streamlit-expanderHeader {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-light) !important;
    border-radius: 10px !important; font-weight: 600 !important;
    color: var(--text-primary) !important; font-size: 0.9rem !important;
}
.streamlit-expanderContent {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--border-light) !important;
    border-top: none !important; border-radius: 0 0 10px 10px !important;
}

.stAlert { border-radius: 10px !important; border: none !important; }
hr { border-color: var(--border-light) !important; margin: 1.5rem 0 !important; }

.tag {
    display: inline-block; padding: 3px 10px; border-radius: 50px;
    font-size: 0.72rem; font-weight: 700;
}
.tag-green  { background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid #10b981; }
.tag-orange { background: rgba(245,158,11,0.15); color: #fbbf24; border: 1px solid #f59e0b; }
.tag-red    { background: rgba(239,68,68,0.15);  color: #f87171; border: 1px solid #ef4444; }
.tag-blue   { background: rgba(59,130,246,0.15); color: #93c5fd; border: 1px solid #3b82f6; }

.status-bar {
    display: flex; align-items: center; gap: 12px;
    background: var(--bg-secondary); border: 1px solid var(--border-light);
    border-radius: 10px; padding: 0.7rem 1.2rem; margin-bottom: 1.5rem;
    font-size: 0.8rem;
}

/* FIX: prevent expander arrow icon from bleeding into adjacent elements */
.stExpander { margin-top: 0.5rem !important; }
[data-testid="stExpander"] { margin-top: 0.5rem !important; }
</style>
""", unsafe_allow_html=True)

# ── Session state defaults ─────────────────────────────────────────────────
def _init():
    defaults = {
        "step": 0,
        "problem_type": None,
        "df_raw": None,
        "df": None,
        "target_col": None,
        "selected_features": None,
        "X_train": None, "X_test": None,
        "y_train": None, "y_test": None,
        "model": None,
        "model_name": None,
        "kfold_results": None,
        "outlier_mask": None,
        "scaler": None,
        "feature_cols": None,
        "cv_k": 5,
        "best_params": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init()

STEPS = [
    ("🎯","Problem Type","01"),
    ("📂","Input Data","02"),
    ("🔬","EDA","03"),
    ("🔧","Engineering","04"),
    ("✂️","Features","05"),
    ("⚡","Split","06"),
    ("🤖","Model","07"),
    ("🏋️","Training","08"),
    ("📊","Metrics","09"),
    ("🎛️","Tuning","10"),
]

def _make_numeric(df, feature_cols):
    result = pd.DataFrame(index=df.index)
    dropped = []
    encoded = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            result[col] = series
        else:
            n_unique = series.nunique()
            if n_unique <= 20:
                codes, _ = pd.factorize(series)
                result[col] = codes
                encoded.append(col)
            else:
                dropped.append(col)
    return result, dropped, encoded

# ── Helpers ────────────────────────────────────────────────────────────────
def render_pipeline_stepper():
    html = '<div class="pipeline-container">'
    cur = st.session_state.step
    for i, (icon, label, num) in enumerate(STEPS):
        cls = "active" if i == cur else ("done" if i < cur else "locked")
        html += f"""
        <div class="pipeline-step {cls}">
            <div class="step-num">{num}</div>
            <div class="step-icon">{icon}</div>
            <div class="step-label">{label}</div>
        </div>"""
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

def render_hero():
    cur_step = STEPS[st.session_state.step]
    pct = int((st.session_state.step / (len(STEPS)-1)) * 100) if st.session_state.step > 0 else 0
    st.markdown(f"""
    <div class="hero-banner">
        <div class="hero-badge">✦ ML Pipeline Studio</div>
        <h1 class="hero-title">Intelligent ML Pipeline</h1>
        <p class="hero-sub">
            A fully interactive, end-to-end machine learning workflow &nbsp;|&nbsp;
            Current Step: <strong style="color:#a78bfa">{cur_step[0]} {cur_step[1]}</strong>
            &nbsp;|&nbsp; Progress: <strong style="color:#34d399">{pct}%</strong>
        </p>
    </div>
    """, unsafe_allow_html=True)

def card(title, icon="", accent="purple"):
    clr = {"purple":"#7c3aed","cyan":"#06b6d4","pink":"#ec4899","green":"#10b981","orange":"#f59e0b"}.get(accent,"#7c3aed")
    st.markdown(f"""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.6rem">
        <div style="height:28px;width:4px;border-radius:4px;background:{clr}"></div>
        <span style="font-size:1.05rem;font-weight:700;color:#f1f5f9">{icon} {title}</span>
    </div>""", unsafe_allow_html=True)

def metric_row(metrics, colors=None):
    defaults = ["purple","cyan","pink","green","orange"]
    cols = st.columns(len(metrics))
    for i, (label, val) in enumerate(metrics):
        c = (colors[i] if colors else defaults[i % len(defaults)])
        with cols[i]:
            st.markdown(f"""
            <div class="metric-chip {c}">
                <div class="metric-value">{val}</div>
                <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

def plotly_dark(fig, h=400):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(13,15,26,0.8)",
        font=dict(family="Inter", color="#94a3b8"),
        margin=dict(l=20,r=20,t=30,b=20),
        height=h,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig

def nav_buttons(back=True, forward_label="Next →", forward_key="nxt"):
    cols = st.columns([1,4,1]) if back else st.columns([5,1])
    if back:
        if cols[0].button("Back", key=f"back_{forward_key}"):
            st.session_state.step -= 1
            st.rerun()
        clicked = cols[2].button(forward_label, key=forward_key)
    else:
        clicked = cols[1].button(forward_label, key=forward_key)
    return clicked

# ══════════════════════════════════════════════════════════════════════════════
# STEP 0 – Problem Type
# ══════════════════════════════════════════════════════════════════════════════
def step_problem_type():
    st.markdown("""
    <div class="card">
    <div style="text-align:center;padding:1rem 0 0">
        <div style="font-size:3rem;margin-bottom:1rem">🎯</div>
        <h2 style="font-size:1.6rem;font-weight:800;color:#f1f5f9;margin:0 0 0.5rem">
            What problem are we solving?
        </h2>
        <p style="color:#94a3b8;font-size:0.95rem;margin:0 0 2rem">
            Select the ML problem type to configure the entire pipeline
        </p>
    </div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("""
        <div class="card" style="border-color:rgba(124,58,237,0.4);text-align:center;cursor:pointer">
            <div style="font-size:2.5rem;margin-bottom:0.5rem">🔵</div>
            <h3 style="color:#a78bfa;margin:0 0 0.5rem">Classification</h3>
            <p style="color:#94a3b8;font-size:0.85rem">
                Predict <strong style="color:#f1f5f9">discrete categories</strong><br>
                (e.g. spam/not-spam, disease/healthy)
            </p>
            <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:1rem">
                <span class="tag tag-blue">Logistic Reg</span>
                <span class="tag tag-blue">SVM</span>
                <span class="tag tag-blue">Random Forest</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Select Classification", key="cls_btn", use_container_width=True):
            st.session_state.problem_type = "Classification"
            st.session_state.step = 1
            st.rerun()

    with c2:
        st.markdown("""
        <div class="card" style="border-color:rgba(6,182,212,0.4);text-align:center;cursor:pointer">
            <div style="font-size:2.5rem;margin-bottom:0.5rem">📈</div>
            <h3 style="color:#67e8f9;margin:0 0 0.5rem">Regression</h3>
            <p style="color:#94a3b8;font-size:0.85rem">
                Predict <strong style="color:#f1f5f9">continuous values</strong><br>
                (e.g. house price, temperature, sales)
            </p>
            <div style="display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:1rem">
                <span class="tag tag-green">Linear Reg</span>
                <span class="tag tag-green">SVR</span>
                <span class="tag tag-green">Random Forest</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Select Regression", key="reg_btn", use_container_width=True):
            st.session_state.problem_type = "Regression"
            st.session_state.step = 1
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 – Input Data
# ══════════════════════════════════════════════════════════════════════════════
def step_input_data():
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    card("Input Data & Target Selection", "📂", "cyan")

    tab1, tab2 = st.tabs(["Upload / Sample Data", "PCA Exploration"])

    with tab1:
        c1, c2 = st.columns([3,2], gap="large")
        with c1:
            uploaded = st.file_uploader(
                "Upload CSV / Excel file",
                type=["csv","xlsx","xls"],
                help="Supports CSV and Excel formats"
            )
            if uploaded:
                try:
                    if uploaded.name.endswith(".csv"):
                        df = pd.read_csv(uploaded)
                    else:
                        df = pd.read_excel(uploaded)
                    st.session_state.df_raw = df.copy()
                    st.session_state.df = df.copy()
                    st.success(f"Loaded **{df.shape[0]:,}** rows x **{df.shape[1]}** columns")
                except Exception as e:
                    st.error(f"Error reading file: {e}")

        with c2:
            st.markdown("**Or use a sample dataset:**")
            sample_choice = st.selectbox(
                "Sample datasets",
                ["None","Iris (Classification)", "Breast Cancer (Classification)",
                 "Wine (Classification)", "Diabetes (Regression)", "California Housing (Regression)"],
                key="sample_sel"
            )
            if st.button("Load Sample", key="load_sample"):
                df = _load_sample(sample_choice)
                if df is not None:
                    st.session_state.df_raw = df.copy()
                    st.session_state.df = df.copy()
                    st.rerun()

        if st.session_state.df is not None:
            df = st.session_state.df
            metric_row([
                ("Rows", f"{df.shape[0]:,}"),
                ("Columns", f"{df.shape[1]}"),
                ("Numeric", f"{df.select_dtypes(include=np.number).shape[1]}"),
                ("Missing", f"{df.isnull().sum().sum()}"),
            ])

            # spacer prevents arrow-icon bleed into next elements
            st.write("")

            non_num_cols = df.select_dtypes(exclude=np.number).columns.tolist()
            if non_num_cols:
                st.info(
                    f"**Non-numeric columns detected:** {', '.join(non_num_cols)}. "
                    "Low-cardinality ones will be label-encoded; high-cardinality ones (e.g. names/IDs) "
                    "will be auto-dropped before training."
                )

            st.write("")
            st.markdown("**Select Target Column:**")
            cols = df.columns.tolist()
            target = st.selectbox("Target Feature", cols,
                                  index=len(cols)-1, key="target_sel")
            st.session_state.target_col = target

            feat_cols = [c for c in cols if c != target]
            selected_feats = st.multiselect(
                "Select Input Features (all by default)",
                feat_cols, default=feat_cols, key="feat_sel"
            )
            st.session_state.selected_features = selected_feats

            # ── FIX: use st.write("") before EVERY expander to prevent arrow bleed ──
            st.write("")
            with st.expander("Preview Data (first 50 rows)"):
                st.dataframe(df.head(50), use_container_width=True)

            st.write("")
            with st.expander("Column Statistics"):
                st.dataframe(df.describe(include="all").T, use_container_width=True)

    with tab2:
        if st.session_state.df is None:
            st.info("Upload data first to explore with PCA.")
        else:
            df = st.session_state.df
            target = st.session_state.target_col
            feats  = st.session_state.selected_features or [c for c in df.columns if c != target]

            num_feats = df[feats].select_dtypes(include=np.number).columns.tolist()
            if len(num_feats) < 2:
                st.warning("Need at least 2 numeric features for PCA.")
            else:
                n_comp = st.slider("Number of PCA components to retain", 2, min(len(num_feats),10), 2, key="pca_comp")
                sub = df[num_feats].dropna()
                sc  = StandardScaler()
                Xs  = sc.fit_transform(sub)
                pca = PCA(n_components=n_comp)
                comps = pca.fit_transform(Xs)

                exp_var = pca.explained_variance_ratio_ * 100
                c1, c2 = st.columns(2)
                with c1:
                    pca_df = pd.DataFrame(comps[:,:2], columns=["PC1","PC2"])
                    if target and target in df.columns:
                        pca_df["Target"] = df[target].astype(str).values[:len(pca_df)]
                    fig = px.scatter(pca_df, x="PC1", y="PC2",
                                     color="Target" if "Target" in pca_df else None,
                                     title="PCA - 2D Projection",
                                     color_discrete_sequence=px.colors.qualitative.Vivid)
                    st.plotly_chart(plotly_dark(fig, 380), use_container_width=True)

                with c2:
                    fig2 = go.Figure()
                    fig2.add_bar(x=[f"PC{i+1}" for i in range(n_comp)],
                                 y=exp_var,
                                 marker=dict(color=["#7c3aed","#3b82f6","#06b6d4","#10b981","#f59e0b","#ec4899","#8b5cf6","#14b8a6","#f43f5e","#a78bfa"][:n_comp]))
                    fig2.add_scatter(x=[f"PC{i+1}" for i in range(n_comp)],
                                     y=np.cumsum(exp_var),
                                     mode="lines+markers", name="Cumulative",
                                     line=dict(color="#34d399",width=2))
                    fig2.update_layout(title="Explained Variance (Scree Plot)")
                    st.plotly_chart(plotly_dark(fig2, 380), use_container_width=True)

                if n_comp >= 3 and comps.shape[1] >= 3:
                    pca3 = pd.DataFrame(comps[:,:3], columns=["PC1","PC2","PC3"])
                    if target and target in df.columns:
                        pca3["Target"] = df[target].astype(str).values[:len(pca3)]
                    fig3 = px.scatter_3d(pca3, x="PC1", y="PC2", z="PC3",
                                         color="Target" if "Target" in pca3 else None,
                                         title="PCA - 3D Projection",
                                         color_discrete_sequence=px.colors.qualitative.Vivid,
                                         opacity=0.75)
                    st.plotly_chart(plotly_dark(fig3, 500), use_container_width=True)

    if st.session_state.df is not None and st.session_state.target_col:
        st.write("")
        if nav_buttons(back=False, forward_label="Proceed to EDA", forward_key="data_nxt"):
            st.session_state.step = 2
            st.rerun()

def _load_sample(name):
    from sklearn.datasets import (load_iris, load_breast_cancer,
                                   load_wine, load_diabetes,
                                   fetch_california_housing)
    try:
        if "Iris" in name:
            d = load_iris(); return pd.DataFrame(d.data, columns=d.feature_names).assign(target=d.target)
        if "Breast" in name:
            d = load_breast_cancer(); return pd.DataFrame(d.data, columns=d.feature_names).assign(target=d.target)
        if "Wine" in name:
            d = load_wine(); return pd.DataFrame(d.data, columns=d.feature_names).assign(target=d.target)
        if "Diabetes" in name:
            d = load_diabetes(); return pd.DataFrame(d.data, columns=d.feature_names).assign(target=d.target)
        if "California" in name:
            d = fetch_california_housing(); return pd.DataFrame(d.data, columns=d.feature_names).assign(target=d.target)
    except Exception as e:
        st.error(f"Could not load sample: {e}")
    return None

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 – EDA
# ══════════════════════════════════════════════════════════════════════════════
def step_eda():
    if st.session_state.df is None:
        st.warning("No data loaded. Go back to upload data."); return

    df = st.session_state.df
    target = st.session_state.target_col
    feats  = st.session_state.selected_features or [c for c in df.columns if c != target]
    num_cols = df[feats].select_dtypes(include=np.number).columns.tolist()
    cat_cols = df[feats].select_dtypes(exclude=np.number).columns.tolist()

    card("Exploratory Data Analysis", "🔬", "purple")

    missing_pct = (df.isnull().sum().sum() / (df.shape[0]*df.shape[1]) * 100)
    metric_row([
        ("Shape", f"{df.shape[0]:,}x{df.shape[1]}"),
        ("Numeric Cols", str(len(num_cols))),
        ("Categorical", str(len(cat_cols))),
        ("Missing %", f"{missing_pct:.1f}%"),
        ("Duplicates", str(df.duplicated().sum())),
    ], colors=["purple","cyan","pink","orange","green"])

    st.write("")

    t1, t2, t3, t4, t5 = st.tabs(["Distributions", "Correlations", "Target Analysis", "Missing Values", "Scatter Matrix"])

    with t1:
        card("Feature Distributions", "📊", "cyan")
        if num_cols:
            sel = st.multiselect("Select features to plot", num_cols, default=num_cols[:min(6,len(num_cols))], key="dist_sel")
            if sel:
                ncols = 2
                nrows = (len(sel)+1)//2
                fig = make_subplots(rows=nrows, cols=ncols,
                    subplot_titles=[f"{c}" for c in sel])
                colors = ["#7c3aed","#3b82f6","#06b6d4","#10b981","#f59e0b","#ec4899"]
                for idx, col in enumerate(sel):
                    r, c_ = divmod(idx, ncols)
                    data = df[col].dropna()
                    fig.add_trace(go.Histogram(x=data, name=col,
                        marker_color=colors[idx%len(colors)],
                        opacity=0.8, nbinsx=30), row=r+1, col=c_+1)
                fig.update_layout(showlegend=False)
                st.plotly_chart(plotly_dark(fig, max(400, nrows*200)), use_container_width=True)

                box_fig = go.Figure()
                for i, col in enumerate(sel):
                    box_fig.add_trace(go.Box(y=df[col].dropna(), name=col,
                        marker_color=colors[i%len(colors)], boxmean=True))
                box_fig.update_layout(title="Box Plots - Spread & Outliers")
                st.plotly_chart(plotly_dark(box_fig, 380), use_container_width=True)

        if cat_cols:
            st.markdown("**Categorical Features:**")
            for col in cat_cols[:4]:
                vc = df[col].value_counts().head(20)
                fig = px.bar(x=vc.index.astype(str), y=vc.values,
                             title=f"{col} - Value Counts",
                             color=vc.values,
                             color_continuous_scale="Viridis")
                st.plotly_chart(plotly_dark(fig, 300), use_container_width=True)

    with t2:
        card("Correlation Heatmap", "🔥", "pink")
        if len(num_cols) >= 2:
            corr = df[num_cols].corr()
            fig = px.imshow(corr, text_auto=".2f",
                            color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1,
                            title="Pearson Correlation Matrix",
                            aspect="auto")
            fig.update_traces(textfont_size=9)
            st.plotly_chart(plotly_dark(fig, 550), use_container_width=True)

            st.markdown("**Top Correlated Pairs:**")
            corr_pairs = corr.abs().unstack().sort_values(ascending=False)
            corr_pairs = corr_pairs[corr_pairs < 1.0].drop_duplicates().head(10)
            cp_df = pd.DataFrame({"Feature 1": [p[0] for p in corr_pairs.index],
                                  "Feature 2": [p[1] for p in corr_pairs.index],
                                  "Correlation": corr_pairs.values})
            st.dataframe(cp_df.style.background_gradient(subset=["Correlation"],
                         cmap="RdBu_r"), use_container_width=True)
        else:
            st.info("Need at least 2 numeric features.")

    with t3:
        card("Target Variable Analysis", "🎯", "green")
        if target and target in df.columns:
            tdata = df[target]
            if tdata.nunique() <= 20:
                vc   = tdata.value_counts()
                fig1 = px.pie(values=vc.values, names=vc.index.astype(str),
                              title="Class Distribution",
                              color_discrete_sequence=px.colors.qualitative.Vivid,
                              hole=0.45)
                fig2 = px.bar(x=vc.index.astype(str), y=vc.values,
                              title="Class Counts",
                              color=vc.values, color_continuous_scale="Purples")
                c1, c2 = st.columns(2)
                with c1: st.plotly_chart(plotly_dark(fig1, 360), use_container_width=True)
                with c2: st.plotly_chart(plotly_dark(fig2, 360), use_container_width=True)
            else:
                fig = px.histogram(df, x=target, nbins=50,
                                   title=f"Distribution of {target}",
                                   color_discrete_sequence=["#7c3aed"])
                st.plotly_chart(plotly_dark(fig, 380), use_container_width=True)

            if num_cols:
                st.markdown("**Feature vs Target Relationships:**")
                sel2 = st.multiselect("Pick features", num_cols, default=num_cols[:min(3,len(num_cols))], key="fvt")
                for col in sel2:
                    if tdata.nunique() <= 10:
                        fig = px.box(df, x=target, y=col, color=target,
                                     title=f"{col} by {target}",
                                     color_discrete_sequence=px.colors.qualitative.Vivid)
                    else:
                        fig = px.scatter(df, x=col, y=target, opacity=0.5,
                                         title=f"{col} vs {target}",
                                         trendline="ols",
                                         color_discrete_sequence=["#7c3aed"])
                    st.plotly_chart(plotly_dark(fig, 350), use_container_width=True)

    with t4:
        card("Missing Values Analysis", "🟡", "orange")
        missing = df.isnull().sum().reset_index()
        missing.columns = ["Column","Missing Count"]
        missing["Missing %"] = (missing["Missing Count"] / len(df) * 100).round(2)
        missing = missing[missing["Missing Count"] > 0].sort_values("Missing Count", ascending=False)
        if missing.empty:
            st.success("No missing values detected!")
        else:
            fig = px.bar(missing, x="Column", y="Missing %",
                         title="Missing Values by Column",
                         color="Missing %", color_continuous_scale="Oranges")
            st.plotly_chart(plotly_dark(fig, 380), use_container_width=True)
            st.dataframe(missing, use_container_width=True)

    with t5:
        card("Scatter Plot Matrix", "📉", "cyan")
        scatter_cols = num_cols[:min(5, len(num_cols))]
        if len(scatter_cols) >= 2:
            sdf = df[scatter_cols + ([target] if target in df.columns else [])].copy()
            if target in sdf.columns:
                sdf[target] = sdf[target].astype(str)
            fig = px.scatter_matrix(sdf,
                                    dimensions=scatter_cols,
                                    color=target if target in sdf else None,
                                    opacity=0.6,
                                    color_discrete_sequence=px.colors.qualitative.Vivid)
            fig.update_traces(diagonal_visible=False, marker_size=3)
            st.plotly_chart(plotly_dark(fig, 600), use_container_width=True)
        else:
            st.info("Need at least 2 numeric features.")

    st.divider()
    if nav_buttons(back=True, forward_label="Go to Data Engineering", forward_key="eda_nxt"):
        st.session_state.step = 3
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 – Data Engineering & Cleaning
# ══════════════════════════════════════════════════════════════════════════════
def step_engineering():
    if st.session_state.df is None:
        st.warning("No data loaded."); return

    df = st.session_state.df.copy()
    target = st.session_state.target_col
    feats  = st.session_state.selected_features or [c for c in df.columns if c != target]
    num_cols = [c for c in feats if c in df.select_dtypes(include=np.number).columns]

    card("Data Engineering & Cleaning", "🔧", "orange")

    t1, t2, t3 = st.tabs(["Missing Value Imputation", "Outlier Detection", "Feature Scaling"])

    with t1:
        card("Handle Missing Values", "🩹", "cyan")
        missing_cols = [c for c in num_cols if df[c].isnull().any()]
        if not missing_cols:
            st.success("No missing values in numeric features!")
        else:
            st.warning(f"{len(missing_cols)} columns have missing values")
            strat_global = st.radio("Global imputation strategy",
                                    ["Mean", "Median", "Mode", "Constant (0)"],
                                    horizontal=True, key="imp_strat")
            per_col = st.checkbox("Set per-column strategy", key="per_col")

            strategies = {}
            if per_col:
                for col in missing_cols:
                    strategies[col] = st.selectbox(f"Strategy for {col}",
                                                    ["Mean","Median","Mode","Constant (0)"],
                                                    key=f"strat_{col}")
            else:
                for col in missing_cols: strategies[col] = strat_global

            if st.button("Apply Imputation", key="apply_imp"):
                for col, strat in strategies.items():
                    if strat == "Mean":       df[col].fillna(df[col].mean(), inplace=True)
                    elif strat == "Median":   df[col].fillna(df[col].median(), inplace=True)
                    elif strat == "Mode":     df[col].fillna(df[col].mode()[0], inplace=True)
                    else:                     df[col].fillna(0, inplace=True)
                st.session_state.df = df
                st.success("Imputation applied!")
                st.rerun()

    with t2:
        card("Outlier Detection & Removal", "🚨", "pink")
        method = st.selectbox("Detection Method",
                              ["IQR (Interquartile Range)", "Isolation Forest",
                               "DBSCAN", "OPTICS"], key="outlier_method")
        sel_outlier_cols = st.multiselect("Columns to check",
                                          num_cols, default=num_cols[:min(5,len(num_cols))],
                                          key="outlier_cols")

        if st.button("Detect Outliers", key="detect_out"):
            mask = _detect_outliers(df, sel_outlier_cols, method)
            st.session_state.outlier_mask = mask
            n_out = mask.sum()
            st.markdown(f"""
            <div class="metric-chip orange" style="display:inline-block;margin-bottom:1rem">
                <div class="metric-value">{n_out}</div>
                <div class="metric-label">Outliers Detected ({n_out/len(df)*100:.1f}%)</div>
            </div>""", unsafe_allow_html=True)

            if n_out > 0 and sel_outlier_cols:
                c1, c2 = st.columns(2)
                with c1:
                    fig = px.scatter(x=range(len(df)), y=df[sel_outlier_cols[0]],
                                     color=mask.astype(str),
                                     color_discrete_map={"True":"#ef4444","False":"#3b82f6"},
                                     title=f"Outliers in {sel_outlier_cols[0]}",
                                     labels={"x":"Index","y":sel_outlier_cols[0]})
                    st.plotly_chart(plotly_dark(fig, 350), use_container_width=True)
                with c2:
                    out_df = df[mask]
                    st.markdown("**Outlier Samples (first 20):**")
                    st.dataframe(out_df.head(20), use_container_width=True)

        if st.session_state.outlier_mask is not None and st.session_state.outlier_mask.sum() > 0:
            st.markdown("---")
            st.markdown(f"**Remove {st.session_state.outlier_mask.sum()} detected outliers?**")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("Remove Outliers", key="rm_out", type="primary"):
                    df = df[~st.session_state.outlier_mask].reset_index(drop=True)
                    st.session_state.df = df
                    st.session_state.outlier_mask = None
                    st.success(f"Outliers removed. New shape: {df.shape}")
                    st.rerun()
            with c2:
                if st.button("Keep Outliers", key="keep_out"):
                    st.session_state.outlier_mask = None
                    st.info("Outliers kept.")
                    st.rerun()

    with t3:
        card("Feature Scaling", "⚖️", "green")
        scale_method = st.radio("Scaling method",
                                ["None","StandardScaler","MinMaxScaler","RobustScaler"],
                                horizontal=True, key="scale_meth")
        if st.button("Apply Scaling", key="apply_scale"):
            if scale_method != "None":
                from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
                scalers = {"StandardScaler": StandardScaler,
                           "MinMaxScaler": MinMaxScaler,
                           "RobustScaler": RobustScaler}
                sc = scalers[scale_method]()
                df[num_cols] = sc.fit_transform(df[num_cols])
                st.session_state.df = df
                st.session_state.scaler = sc
                st.success(f"{scale_method} applied!")
            else:
                st.info("No scaling applied.")

    cur_df = st.session_state.df
    metric_row([
        ("Current Rows", f"{cur_df.shape[0]:,}"),
        ("Current Cols", f"{cur_df.shape[1]}"),
        ("Missing", f"{cur_df.isnull().sum().sum()}"),
    ], colors=["purple","cyan","green"])

    st.divider()
    if nav_buttons(back=True, forward_label="Go to Feature Selection", forward_key="eng_nxt"):
        st.session_state.step = 4
        st.rerun()

def _detect_outliers(df, cols, method):
    sub = df[cols].dropna()
    idx = sub.index
    mask = pd.Series(False, index=df.index)

    if "IQR" in method:
        for col in cols:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            mask |= (df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)
    elif "Isolation" in method:
        from sklearn.ensemble import IsolationForest
        clf = IsolationForest(contamination=0.05, random_state=42)
        preds = clf.fit_predict(sub)
        outlier_idx = idx[preds == -1]
        mask.loc[outlier_idx] = True
    elif "DBSCAN" in method:
        from sklearn.cluster import DBSCAN
        from sklearn.preprocessing import StandardScaler
        Xs = StandardScaler().fit_transform(sub)
        labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(Xs)
        outlier_idx = idx[labels == -1]
        mask.loc[outlier_idx] = True
    elif "OPTICS" in method:
        from sklearn.cluster import OPTICS
        from sklearn.preprocessing import StandardScaler
        Xs = StandardScaler().fit_transform(sub)
        labels = OPTICS(min_samples=5).fit_predict(Xs)
        outlier_idx = idx[labels == -1]
        mask.loc[outlier_idx] = True

    return mask

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 – Feature Selection
# ══════════════════════════════════════════════════════════════════════════════
def step_feature_selection():
    if st.session_state.df is None:
        st.warning("No data loaded."); return

    df = st.session_state.df
    target = st.session_state.target_col
    feats  = st.session_state.selected_features or [c for c in df.columns if c != target]
    num_feats = [c for c in feats if c in df.select_dtypes(include=np.number).columns and c != target]

    card("Feature Selection", "✂️", "purple")

    t1, t2, t3 = st.tabs(["Variance Threshold", "Correlation Filter", "Information Gain"])

    with t1:
        card("Variance Threshold", "📉", "cyan")
        thresh = st.slider("Minimum variance threshold", 0.0, 2.0, 0.0, 0.01, key="var_thresh")
        if st.button("Apply Variance Filter", key="var_btn"):
            from sklearn.feature_selection import VarianceThreshold
            sub = df[num_feats].dropna()
            sel = VarianceThreshold(threshold=thresh)
            sel.fit(sub)
            kept = [num_feats[i] for i, s in enumerate(sel.get_support()) if s]
            removed = [c for c in num_feats if c not in kept]

            vars_df = pd.DataFrame({
                "Feature": num_feats,
                "Variance": df[num_feats].var().values,
                "Selected": sel.get_support()
            }).sort_values("Variance", ascending=False)
            fig = px.bar(vars_df, x="Feature", y="Variance",
                         color="Selected",
                         color_discrete_map={True:"#10b981", False:"#ef4444"},
                         title="Feature Variances")
            st.plotly_chart(plotly_dark(fig, 380), use_container_width=True)
            st.success(f"Kept {len(kept)} / {len(num_feats)} features")
            if removed: st.warning(f"Removed: {', '.join(removed)}")
            st.session_state.feature_cols = kept

    with t2:
        card("Correlation with Target", "🔗", "pink")
        corr_thresh = st.slider("Minimum |correlation| with target", 0.0, 1.0, 0.1, 0.01, key="corr_thr")
        if target in df.columns and pd.api.types.is_numeric_dtype(df[target]):
            corrs = df[num_feats].corrwith(df[target]).abs().sort_values(ascending=False)
        else:
            corrs = pd.Series(dtype=float)

        if not corrs.empty:
            kept_corr = corrs[corrs >= corr_thresh].index.tolist()
            fig = px.bar(x=corrs.index, y=corrs.values,
                         color=corrs.values >= corr_thresh,
                         color_discrete_map={True:"#10b981", False:"#ef4444"},
                         title=f"|Correlation| with {target} (threshold={corr_thresh})")
            st.plotly_chart(plotly_dark(fig, 380), use_container_width=True)

            if st.button("Apply Correlation Filter", key="corr_btn"):
                st.session_state.feature_cols = kept_corr
                st.success(f"Selected {len(kept_corr)} features")
        else:
            st.info("Target must be numeric for correlation filter.")

    with t3:
        card("Information Gain (Mutual Information)", "🎯", "green")
        if st.button("Compute Information Gain", key="ig_btn"):
            from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
            sub = df[num_feats + [target]].dropna()
            X_ = sub[num_feats]
            y_ = sub[target]
            try:
                if st.session_state.problem_type == "Classification":
                    mi = mutual_info_classif(X_, y_, random_state=42)
                else:
                    mi = mutual_info_regression(X_, y_, random_state=42)
                mi_df = pd.DataFrame({"Feature": num_feats, "MI Score": mi}).sort_values("MI Score", ascending=False)
                fig = px.bar(mi_df, x="Feature", y="MI Score",
                             color="MI Score", color_continuous_scale="Viridis",
                             title="Mutual Information with Target")
                st.plotly_chart(plotly_dark(fig, 400), use_container_width=True)
                st.dataframe(mi_df, use_container_width=True)

                n_top = st.slider("Keep top N features by MI", 1, len(num_feats), min(len(num_feats),5), key="n_top")
                if st.button("Apply MI Selection", key="mi_apply"):
                    top_feats = mi_df.head(n_top)["Feature"].tolist()
                    st.session_state.feature_cols = top_feats
                    st.success(f"Kept top {n_top} features")
            except Exception as e:
                st.error(f"Error: {e}")

    # ── FIX: Active features block — use pure st.write() calls, NO unsafe_allow_html inline tags ──
    final_feats = st.session_state.feature_cols or num_feats
    st.divider()

    st.write(f"**Active features for modelling ({len(final_feats)}):**")
    # Render tags in a dedicated container to avoid expander arrow bleed
    tags_container = st.container()
    with tags_container:
        tag_html = "".join([
            f'<span style="display:inline-block;margin:3px 4px;padding:4px 12px;'
            f'border-radius:50px;font-size:0.75rem;font-weight:700;'
            f'background:rgba(59,130,246,0.15);color:#93c5fd;'
            f'border:1px solid #3b82f6;">{f}</span>'
            for f in final_feats
        ])
        st.markdown(
            f'<div style="margin:8px 0 16px 0;line-height:2.2;">{tag_html}</div>',
            unsafe_allow_html=True
        )

    # ── FIX: st.write("") spacer BEFORE expander prevents arrow icon bleed ──
    st.write("")
    with st.expander("Manual Feature Override"):
        all_feats = [c for c in (st.session_state.selected_features or []) if c != target]
        manual = st.multiselect("Select features manually", all_feats if all_feats else num_feats,
                                default=final_feats, key="manual_feat")
        if st.button("Apply Manual Selection", key="manual_btn"):
            st.session_state.feature_cols = manual
            st.success("Manual selection applied")
            st.rerun()

    st.divider()
    if nav_buttons(back=True, forward_label="Go to Data Split", forward_key="feat_nxt"):
        st.session_state.step = 5
        st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 – Data Split
# ══════════════════════════════════════════════════════════════════════════════
def step_split():
    if st.session_state.df is None:
        st.warning("No data loaded."); return

    df = st.session_state.df
    target = st.session_state.target_col
    feats  = st.session_state.feature_cols or \
             [c for c in (st.session_state.selected_features or df.columns.tolist()) if c != target]
    feats  = [c for c in feats if c in df.columns and c != target]

    card("Train / Test Split", "⚡", "cyan")

    c1, c2, c3 = st.columns(3)
    with c1: test_size = st.slider("Test size %", 10, 40, 20, 5, key="test_sz") / 100
    with c2: random_state = st.number_input("Random seed", 0, 9999, 42, key="rng")
    with c3: stratify_opt = st.checkbox("Stratify split (Classification)", key="stratify",
                                         value=(st.session_state.problem_type=="Classification"))

    X_preview, will_drop, will_encode = _make_numeric(df, feats)
    if will_encode:
        st.info(f"**Will label-encode (low cardinality):** {', '.join(will_encode)}")
    if will_drop:
        st.warning(
            f"**Will auto-drop (high-cardinality strings):** {', '.join(will_drop)}\n\n"
            "Go back to Feature Selection to exclude these manually if needed."
        )
    remaining_feats = list(X_preview.columns)
    if remaining_feats:
        st.success(f"**Features that will be used for training:** {', '.join(remaining_feats)}")

    st.write("")
    if st.button("Split Data", key="split_btn", type="primary"):
        from sklearn.model_selection import train_test_split

        sub = df[feats + [target]].dropna()
        X_num, dropped, encoded = _make_numeric(sub, feats)
        y = sub[target]

        if X_num.empty:
            st.error("No usable numeric features remain after encoding/dropping. Please review your feature selection.")
            return

        strat = y if stratify_opt and y.nunique() <= 20 else None
        try:
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_num, y,
                test_size=test_size,
                random_state=int(random_state),
                stratify=strat
            )
            st.session_state.X_train = X_tr
            st.session_state.X_test  = X_te
            st.session_state.y_train = y_tr
            st.session_state.y_test  = y_te
            st.session_state.feature_cols = list(X_num.columns)
            st.success(f"Split complete! Using {len(X_num.columns)} features.")
            if dropped:
                st.warning(f"Dropped high-cardinality columns: {', '.join(dropped)}")
            if encoded:
                st.info(f"Label-encoded columns: {', '.join(encoded)}")
        except Exception as e:
            st.error(f"Split error: {e}")

    if st.session_state.X_train is not None:
        Xtr = st.session_state.X_train
        Xte = st.session_state.X_test
        ytr = st.session_state.y_train
        yte = st.session_state.y_test

        st.write("")
        metric_row([
            ("Train Samples", f"{len(Xtr):,}"),
            ("Test Samples",  f"{len(Xte):,}"),
            ("Features",      f"{Xtr.shape[1]}"),
            ("Train %",       f"{len(Xtr)/(len(Xtr)+len(Xte))*100:.0f}%"),
        ], colors=["purple","cyan","green","orange"])

        c1, c2 = st.columns(2)
        with c1:
            split_fig = go.Figure(go.Pie(
                values=[len(Xtr), len(Xte)],
                labels=["Train","Test"],
                hole=0.55,
                marker_colors=["#7c3aed","#06b6d4"],
            ))
            split_fig.update_layout(title="Train / Test Split")
            st.plotly_chart(plotly_dark(split_fig, 320), use_container_width=True)

        with c2:
            if ytr.nunique() <= 15:
                tr_dist = ytr.value_counts()
                te_dist = yte.value_counts()
                bar_fig = go.Figure()
                bar_fig.add_bar(name="Train", x=tr_dist.index.astype(str), y=tr_dist.values, marker_color="#7c3aed")
                bar_fig.add_bar(name="Test",  x=te_dist.index.astype(str), y=te_dist.values, marker_color="#06b6d4")
                bar_fig.update_layout(barmode="group", title="Class Distribution in Splits")
                st.plotly_chart(plotly_dark(bar_fig, 320), use_container_width=True)
            else:
                st.plotly_chart(plotly_dark(
                    px.histogram(x=ytr, title="Train target distribution",
                                 color_discrete_sequence=["#7c3aed"]), 320),
                    use_container_width=True)

    st.divider()
    if nav_buttons(back=True, forward_label="Go to Model Selection", forward_key="split_nxt"):
        if st.session_state.X_train is None:
            st.warning("Please split the data first.")
        else:
            st.session_state.step = 6
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 – Model Selection
# ══════════════════════════════════════════════════════════════════════════════
def step_model_selection():
    card("Model Selection", "🤖", "purple")

    problem = st.session_state.problem_type

    if problem == "Classification":
        models_info = {
            "Logistic Regression": {"desc": "Linear classifier using sigmoid activation. Fast & interpretable.", "icon": "📐", "color": "#7c3aed"},
            "SVM (Support Vector Machine)": {"desc": "Finds optimal hyperplane. Highly effective in high-dim spaces.", "icon": "⚡", "color": "#3b82f6"},
            "Random Forest": {"desc": "Ensemble of decision trees. Robust, handles non-linearity.", "icon": "🌲", "color": "#10b981"},
            "K-Nearest Neighbors": {"desc": "Classifies based on distance to k nearest neighbours.", "icon": "🔍", "color": "#f59e0b"},
            "Gradient Boosting": {"desc": "Sequential boosting for powerful classification.", "icon": "🚀", "color": "#ec4899"},
        }
    else:
        models_info = {
            "Linear Regression": {"desc": "Simple linear relationship between features and target.", "icon": "📈", "color": "#7c3aed"},
            "SVR (Support Vector Regression)": {"desc": "SVM adapted for regression tasks.", "icon": "⚡", "color": "#3b82f6"},
            "Random Forest Regressor": {"desc": "Ensemble of decision trees for regression.", "icon": "🌲", "color": "#10b981"},
            "Ridge Regression": {"desc": "Linear regression with L2 regularization.", "icon": "🎯", "color": "#f59e0b"},
            "Gradient Boosting Regressor": {"desc": "Sequential boosting for regression.", "icon": "🚀", "color": "#ec4899"},
        }

    cols = st.columns(len(models_info))
    for i, (mname, minfo) in enumerate(models_info.items()):
        with cols[i]:
            selected = st.session_state.model_name == mname
            border = minfo["color"] if selected else "#1e293b"
            st.markdown(f"""
            <div class="card" style="border-color:{border};text-align:center;min-height:180px">
                <div style="font-size:2rem">{minfo['icon']}</div>
                <div style="font-size:0.8rem;font-weight:700;color:#f1f5f9;margin:0.4rem 0 0.3rem;line-height:1.3">{mname}</div>
                <div style="font-size:0.7rem;color:#94a3b8;line-height:1.4">{minfo['desc']}</div>
                {'<div class="tag tag-green" style="margin-top:8px">Selected</div>' if selected else ''}
            </div>""", unsafe_allow_html=True)
            if st.button(f"Select", key=f"sel_model_{i}"):
                st.session_state.model_name = mname
                st.rerun()

    if st.session_state.model_name:
        st.write("")
        st.markdown("---")
        mname = st.session_state.model_name
        card(f"Configure: {mname}", "⚙️", "cyan")

        model_obj = _build_model(mname, problem)
        if model_obj is not None:
            st.session_state.model = model_obj
            st.success(f"**{mname}** ready to train")

    st.divider()
    if nav_buttons(back=True, forward_label="Go to Training", forward_key="model_nxt"):
        if st.session_state.model is None:
            st.warning("Please select a model first.")
        else:
            st.session_state.step = 7
            st.rerun()

def _build_model(name, problem):
    from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
    from sklearn.svm import SVC, SVR
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
    from sklearn.neighbors import KNeighborsClassifier

    c1, c2 = st.columns(2)

    if "Logistic" in name:
        with c1: C = st.number_input("Regularization C", 0.001, 100.0, 1.0, key="lr_C")
        with c2: solver = st.selectbox("Solver", ["lbfgs","liblinear","saga"], key="lr_solver")
        return LogisticRegression(C=C, solver=solver, max_iter=1000, random_state=42)
    elif "SVM" in name and problem == "Classification":
        with c1: kernel = st.selectbox("Kernel", ["rbf","linear","poly","sigmoid"], key="svm_kernel")
        with c2: C = st.number_input("C (regularization)", 0.01, 100.0, 1.0, key="svm_C")
        gamma = st.selectbox("Gamma", ["scale","auto"], key="svm_gamma")
        return SVC(kernel=kernel, C=C, gamma=gamma, probability=True, random_state=42)
    elif "SVR" in name:
        with c1: kernel = st.selectbox("Kernel", ["rbf","linear","poly"], key="svr_kernel")
        with c2: C = st.number_input("C", 0.01, 100.0, 1.0, key="svr_C")
        return SVR(kernel=kernel, C=C)
    elif "Random Forest" in name and problem == "Classification":
        with c1: n_est = st.slider("n_estimators", 10, 500, 100, key="rf_n")
        with c2: max_d = st.slider("max_depth", 1, 30, 10, key="rf_d")
        return RandomForestClassifier(n_estimators=n_est, max_depth=max_d, random_state=42, n_jobs=-1)
    elif "Random Forest" in name:
        with c1: n_est = st.slider("n_estimators", 10, 500, 100, key="rfr_n")
        with c2: max_d = st.slider("max_depth", 1, 30, 10, key="rfr_d")
        return RandomForestRegressor(n_estimators=n_est, max_depth=max_d, random_state=42, n_jobs=-1)
    elif "Linear Regression" in name:
        return LinearRegression()
    elif "Ridge" in name:
        alpha = st.number_input("Alpha (regularization)", 0.001, 100.0, 1.0, key="ridge_a")
        return Ridge(alpha=alpha)
    elif "KNN" in name or "K-Nearest" in name:
        with c1: k = st.slider("n_neighbors (k)", 1, 30, 5, key="knn_k")
        with c2: metric = st.selectbox("Distance metric", ["euclidean","manhattan","minkowski"], key="knn_m")
        return KNeighborsClassifier(n_neighbors=k, metric=metric)
    elif "Gradient Boosting" in name and problem == "Classification":
        with c1: n_est = st.slider("n_estimators", 10, 300, 100, key="gb_n")
        with c2: lr_ = st.number_input("Learning rate", 0.001, 1.0, 0.1, key="gb_lr")
        return GradientBoostingClassifier(n_estimators=n_est, learning_rate=lr_, random_state=42)
    elif "Gradient Boosting" in name:
        with c1: n_est = st.slider("n_estimators", 10, 300, 100, key="gbr_n")
        with c2: lr_ = st.number_input("Learning rate", 0.001, 1.0, 0.1, key="gbr_lr")
        return GradientBoostingRegressor(n_estimators=n_est, learning_rate=lr_, random_state=42)
    return None

# ══════════════════════════════════════════════════════════════════════════════
# STEP 7 – Model Training & K-Fold Validation
# ══════════════════════════════════════════════════════════════════════════════
def step_training():
    if st.session_state.X_train is None:
        st.warning("Split data first."); return
    if st.session_state.model is None:
        st.warning("Select a model first."); return

    card("Model Training & K-Fold Cross-Validation", "🏋️", "purple")

    c1, c2 = st.columns(2)
    with c1:
        k = st.number_input("K-Fold value (K)", min_value=2, max_value=20, value=5, step=1, key="k_val")
    with c2:
        shuffle_cv = st.checkbox("Shuffle data in CV", value=True, key="cv_shuffle")

    problem = st.session_state.problem_type

    if problem == "Classification":
        cv_scoring = st.selectbox("Cross-validation scoring metric",
                                  ["accuracy","f1_weighted","roc_auc_ovr_weighted","precision_weighted","recall_weighted"],
                                  key="cv_score_cls")
    else:
        cv_scoring = st.selectbox("Cross-validation scoring metric",
                                  ["r2","neg_mean_squared_error","neg_mean_absolute_error"],
                                  key="cv_score_reg")

    if st.button("Train Model", key="train_btn", type="primary"):
        from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold

        model = st.session_state.model
        X_tr  = st.session_state.X_train
        y_tr  = st.session_state.y_train

        if not all(pd.api.types.is_numeric_dtype(X_tr[c]) for c in X_tr.columns):
            X_tr, _, _ = _make_numeric(X_tr, list(X_tr.columns))
            st.session_state.X_train = X_tr

        with st.spinner("Training model and running K-Fold CV..."):
            try:
                model.fit(X_tr, y_tr)
                st.session_state.model = model

                if problem == "Classification":
                    cv = StratifiedKFold(n_splits=int(k), shuffle=shuffle_cv, random_state=42)
                else:
                    cv = KFold(n_splits=int(k), shuffle=shuffle_cv, random_state=42)

                scores = cross_val_score(model, X_tr, y_tr, cv=cv,
                                         scoring=cv_scoring, n_jobs=-1)
                st.session_state.kfold_results = {
                    "scores": scores, "k": int(k), "metric": cv_scoring
                }
                st.success("Training complete!")
            except Exception as e:
                st.error(f"Training error: {e}")
                return

    if st.session_state.kfold_results:
        res    = st.session_state.kfold_results
        scores = res["scores"]
        k_val  = res["k"]
        metric = res["metric"]

        st.write("")
        metric_row([
            ("Mean CV Score", f"{scores.mean():.4f}"),
            ("Std Dev", f"{scores.std():.4f}"),
            ("Best Fold", f"{scores.max():.4f}"),
            ("Worst Fold", f"{scores.min():.4f}"),
            ("K Folds", str(k_val)),
        ], colors=["purple","cyan","green","orange","pink"])

        c1, c2 = st.columns(2)
        with c1:
            folds_fig = go.Figure()
            folds_fig.add_trace(go.Bar(
                x=[f"Fold {i+1}" for i in range(k_val)],
                y=scores,
                marker=dict(color=scores, colorscale="Viridis", showscale=True,
                            colorbar=dict(title="Score")),
                text=[f"{s:.4f}" for s in scores],
                textposition="outside",
            ))
            folds_fig.add_hline(y=scores.mean(), line_dash="dash",
                                 line_color="#f59e0b", annotation_text=f"Mean={scores.mean():.4f}")
            folds_fig.update_layout(title=f"K-Fold CV Scores ({metric})")
            st.plotly_chart(plotly_dark(folds_fig, 380), use_container_width=True)

        with c2:
            violin_fig = go.Figure()
            violin_fig.add_trace(go.Violin(
                y=scores, box_visible=True, meanline_visible=True,
                line_color="#7c3aed", fillcolor="rgba(124,58,237,0.2)",
                name=metric
            ))
            violin_fig.update_layout(title="Score Distribution (Violin)")
            st.plotly_chart(plotly_dark(violin_fig, 380), use_container_width=True)

    st.divider()
    if nav_buttons(back=True, forward_label="View Performance Metrics", forward_key="train_nxt"):
        if st.session_state.kfold_results is None:
            st.warning("Train the model first.")
        else:
            st.session_state.step = 8
            st.rerun()

# ══════════════════════════════════════════════════════════════════════════════
# STEP 8 – Performance Metrics
# ══════════════════════════════════════════════════════════════════════════════
def step_metrics():
    if st.session_state.model is None or st.session_state.X_test is None:
        st.warning("Train model and split data first."); return

    model   = st.session_state.model
    X_train = st.session_state.X_train
    X_test  = st.session_state.X_test
    y_train = st.session_state.y_train
    y_test  = st.session_state.y_test
    problem = st.session_state.problem_type

    card("Performance Metrics & Overfitting Analysis", "📊", "green")

    try:
        if not all(pd.api.types.is_numeric_dtype(X_train[c]) for c in X_train.columns):
            X_train, _, _ = _make_numeric(X_train, list(X_train.columns))
            st.session_state.X_train = X_train
        if not all(pd.api.types.is_numeric_dtype(X_test[c]) for c in X_test.columns):
            X_test, _, _ = _make_numeric(X_test, list(X_test.columns))
            st.session_state.X_test = X_test
    except Exception as e:
        st.error(f"Could not convert features to numeric: {e}")
        return

    try:
        y_pred_train = model.predict(X_train)
        y_pred_test  = model.predict(X_test)
    except Exception as e:
        st.error(f"Prediction failed: {e}\n\nPlease go back to Step 6 (Split) and re-split, then re-train.")
        return

    if problem == "Classification":
        _classification_metrics(y_train, y_pred_train, y_test, y_pred_test, model, X_test)
    else:
        _regression_metrics(y_train, y_pred_train, y_test, y_pred_test)

    st.divider()
    if nav_buttons(back=True, forward_label="Hyperparameter Tuning", forward_key="metrics_nxt"):
        st.session_state.step = 9
        st.rerun()

def _classification_metrics(y_tr, y_pred_tr, y_te, y_pred_te, model, X_te):
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                  recall_score, confusion_matrix, classification_report,
                                  roc_auc_score, roc_curve)

    acc_tr = accuracy_score(y_tr, y_pred_tr)
    acc_te = accuracy_score(y_te, y_pred_te)
    f1_te  = f1_score(y_te, y_pred_te, average="weighted", zero_division=0)
    prec   = precision_score(y_te, y_pred_te, average="weighted", zero_division=0)
    rec    = recall_score(y_te, y_pred_te, average="weighted", zero_division=0)

    metric_row([
        ("Train Accuracy", f"{acc_tr:.4f}"),
        ("Test Accuracy",  f"{acc_te:.4f}"),
        ("F1 Score",       f"{f1_te:.4f}"),
        ("Precision",      f"{prec:.4f}"),
        ("Recall",         f"{rec:.4f}"),
    ], colors=["purple","cyan","green","orange","pink"])

    st.write("")
    gap = acc_tr - acc_te
    if gap > 0.15:
        st.markdown('<div class="tag tag-red" style="font-size:0.9rem;padding:8px 16px">Possible OVERFITTING (Train acc >> Test acc)</div>', unsafe_allow_html=True)
    elif acc_tr < 0.65 and acc_te < 0.65:
        st.markdown('<div class="tag tag-orange" style="font-size:0.9rem;padding:8px 16px">Possible UNDERFITTING (Both accuracies low)</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="tag tag-green" style="font-size:0.9rem;padding:8px 16px">Model looks well-fitted</div>', unsafe_allow_html=True)

    st.write("")
    t1, t2, t3 = st.tabs(["Confusion Matrix", "ROC Curve", "Classification Report"])

    with t1:
        cm = confusion_matrix(y_te, y_pred_te)
        labels = sorted(y_te.unique())
        fig = px.imshow(cm, text_auto=True,
                        labels=dict(x="Predicted", y="Actual"),
                        x=[str(l) for l in labels],
                        y=[str(l) for l in labels],
                        color_continuous_scale="Purples",
                        title="Confusion Matrix")
        st.plotly_chart(plotly_dark(fig, 450), use_container_width=True)

        cmp_fig = go.Figure(go.Bar(
            x=["Train Accuracy","Test Accuracy"],
            y=[acc_tr, acc_te],
            marker_color=["#7c3aed","#06b6d4"],
            text=[f"{acc_tr:.4f}", f"{acc_te:.4f}"],
            textposition="outside",
        ))
        cmp_fig.update_layout(title="Train vs Test Accuracy", yaxis_range=[0,1.1])
        st.plotly_chart(plotly_dark(cmp_fig, 300), use_container_width=True)

    with t2:
        try:
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_te)
                classes = sorted(y_te.unique())
                roc_fig = go.Figure()
                if len(classes) == 2:
                    fpr, tpr, _ = roc_curve(y_te, proba[:,1], pos_label=classes[1])
                    auc = roc_auc_score(y_te, proba[:,1])
                    roc_fig.add_scatter(x=fpr, y=tpr, name=f"AUC={auc:.4f}",
                                        line=dict(color="#7c3aed", width=2))
                else:
                    from sklearn.preprocessing import label_binarize
                    y_bin = label_binarize(y_te, classes=classes)
                    for i, cls in enumerate(classes):
                        fpr, tpr, _ = roc_curve(y_bin[:,i], proba[:,i])
                        roc_fig.add_scatter(x=fpr, y=tpr, name=f"Class {cls}",
                                            line=dict(width=2))
                roc_fig.add_scatter(x=[0,1], y=[0,1], name="Random",
                                    line=dict(dash="dash", color="#475569"))
                roc_fig.update_layout(title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR")
                st.plotly_chart(plotly_dark(roc_fig, 450), use_container_width=True)
            else:
                st.info("ROC unavailable for this model variant.")
        except Exception as e:
            st.warning(f"ROC plot error: {e}")

    with t3:
        report = classification_report(y_te, y_pred_te, output_dict=True, zero_division=0)
        report_df = pd.DataFrame(report).T.round(4)
        st.dataframe(report_df.style.background_gradient(cmap="Purples", subset=["precision","recall","f1-score"]),
                     use_container_width=True)

def _regression_metrics(y_tr, y_pred_tr, y_te, y_pred_te):
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    rmse_tr = np.sqrt(mean_squared_error(y_tr, y_pred_tr))
    rmse_te = np.sqrt(mean_squared_error(y_te, y_pred_te))
    mae_te  = mean_absolute_error(y_te, y_pred_te)
    r2_tr   = r2_score(y_tr, y_pred_tr)
    r2_te   = r2_score(y_te, y_pred_te)

    metric_row([
        ("Train R2",  f"{r2_tr:.4f}"),
        ("Test R2",   f"{r2_te:.4f}"),
        ("Test RMSE", f"{rmse_te:.4f}"),
        ("Test MAE",  f"{mae_te:.4f}"),
    ], colors=["purple","cyan","green","orange"])

    st.write("")
    if r2_tr - r2_te > 0.2:
        st.markdown('<div class="tag tag-red" style="font-size:0.9rem;padding:8px 16px">Possible OVERFITTING (Train R2 >> Test R2)</div>', unsafe_allow_html=True)
    elif r2_tr < 0.4 and r2_te < 0.4:
        st.markdown('<div class="tag tag-orange" style="font-size:0.9rem;padding:8px 16px">Possible UNDERFITTING (Both R2 values low)</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="tag tag-green" style="font-size:0.9rem;padding:8px 16px">Model looks well-fitted</div>', unsafe_allow_html=True)

    st.write("")
    t1, t2 = st.tabs(["Actual vs Predicted", "Residuals"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(x=y_te, y=y_pred_te, opacity=0.6,
                             labels={"x":"Actual","y":"Predicted"},
                             title="Actual vs Predicted (Test)",
                             trendline="ols",
                             color_discrete_sequence=["#7c3aed"])
            min_v, max_v = float(y_te.min()), float(y_te.max())
            fig.add_scatter(x=[min_v,max_v], y=[min_v,max_v],
                            mode="lines", name="Perfect Fit",
                            line=dict(color="#10b981", dash="dash"))
            st.plotly_chart(plotly_dark(fig, 380), use_container_width=True)
        with c2:
            r2_fig = go.Figure(go.Bar(
                x=["Train R2","Test R2"],
                y=[r2_tr, r2_te],
                marker_color=["#7c3aed","#06b6d4"],
                text=[f"{r2_tr:.4f}", f"{r2_te:.4f}"],
                textposition="outside",
            ))
            r2_fig.update_layout(title="Train vs Test R2", yaxis_range=[min(0,r2_te-0.1),1.1])
            st.plotly_chart(plotly_dark(r2_fig, 380), use_container_width=True)

    with t2:
        residuals = np.array(y_te) - np.array(y_pred_te)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(x=residuals, nbins=40,
                               title="Residual Distribution",
                               color_discrete_sequence=["#7c3aed"])
            st.plotly_chart(plotly_dark(fig, 350), use_container_width=True)
        with c2:
            fig = px.scatter(x=y_pred_te, y=residuals, opacity=0.6,
                             labels={"x":"Predicted","y":"Residual"},
                             title="Residuals vs Predicted",
                             color_discrete_sequence=["#06b6d4"])
            fig.add_hline(y=0, line_dash="dash", line_color="#10b981")
            st.plotly_chart(plotly_dark(fig, 350), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 9 – Hyperparameter Tuning
# ══════════════════════════════════════════════════════════════════════════════
def step_tuning():
    if st.session_state.model is None or st.session_state.X_train is None:
        st.warning("Train a model first."); return

    card("Hyperparameter Tuning", "🎛️", "pink")

    mname   = st.session_state.model_name or "Unknown"
    problem = st.session_state.problem_type
    X_tr    = st.session_state.X_train
    y_tr    = st.session_state.y_train
    X_te    = st.session_state.X_test
    y_te    = st.session_state.y_test

    if not all(pd.api.types.is_numeric_dtype(X_tr[c]) for c in X_tr.columns):
        X_tr, _, _ = _make_numeric(X_tr, list(X_tr.columns))
        st.session_state.X_train = X_tr
    if not all(pd.api.types.is_numeric_dtype(X_te[c]) for c in X_te.columns):
        X_te, _, _ = _make_numeric(X_te, list(X_te.columns))
        st.session_state.X_test = X_te

    c1, c2, c3 = st.columns(3)
    with c1: search_method = st.radio("Search method", ["GridSearchCV","RandomizedSearchCV"], key="search_m", horizontal=True)
    with c2: n_iter = st.number_input("Iterations (Random)", 5, 100, 20, key="n_iter") if "Random" in search_method else None
    with c3: cv_tune = st.number_input("CV Folds (tuning)", 2, 10, 5, key="cv_tune")

    param_grid = _get_param_grid(mname, problem)

    if param_grid:
        st.write("")
        with st.expander("Parameter Grid Preview"):
            st.json(param_grid)

        st.write("")
        if st.button(f"Run {search_method}", key="tune_btn", type="primary"):
            from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
            model_fresh = _fresh_model(mname, problem)
            if model_fresh is None:
                st.error("Cannot tune this model."); return

            scoring = "accuracy" if problem == "Classification" else "r2"

            with st.spinner(f"Running {search_method}... (this may take a while)"):
                try:
                    if "Grid" in search_method:
                        searcher = GridSearchCV(model_fresh, param_grid,
                                                cv=int(cv_tune), scoring=scoring,
                                                n_jobs=-1, verbose=0, refit=True)
                    else:
                        searcher = RandomizedSearchCV(model_fresh, param_grid,
                                                      n_iter=int(n_iter),
                                                      cv=int(cv_tune), scoring=scoring,
                                                      n_jobs=-1, verbose=0, refit=True,
                                                      random_state=42)
                    searcher.fit(X_tr, y_tr)
                    st.session_state.best_params = searcher.best_params_
                    st.session_state.model = searcher.best_estimator_

                    results_df = pd.DataFrame(searcher.cv_results_)
                    st.success(f"Best Score: **{searcher.best_score_:.4f}**")
                    metric_row([
                        ("Best CV Score", f"{searcher.best_score_:.4f}"),
                        ("Candidates Tried", str(len(results_df))),
                    ], colors=["purple","cyan"])

                    st.write("")
                    st.markdown("**Best Parameters:**")
                    st.json(searcher.best_params_)

                    old_s = _get_old_predictions(X_te, y_te, problem)
                    new_pred = searcher.best_estimator_.predict(X_te)

                    if problem == "Classification":
                        from sklearn.metrics import accuracy_score
                        new_s = accuracy_score(y_te, new_pred)
                        metric_label = "Accuracy"
                    else:
                        from sklearn.metrics import r2_score
                        new_s = r2_score(y_te, new_pred)
                        metric_label = "R2"

                    compare_fig = go.Figure(go.Bar(
                        x=["Before Tuning","After Tuning"],
                        y=[old_s, new_s],
                        marker_color=["#3b82f6", "#10b981"],
                        text=[f"{old_s:.4f}", f"{new_s:.4f}"],
                        textposition="outside",
                    ))
                    compare_fig.update_layout(title=f"Tuning Impact on Test {metric_label}",
                                              yaxis_range=[0, 1.1])
                    st.plotly_chart(plotly_dark(compare_fig, 350), use_container_width=True)

                    param_keys = list(param_grid.keys())
                    if len(param_keys) >= 2:
                        try:
                            p1, p2 = f"param_{param_keys[0]}", f"param_{param_keys[1]}"
                            if p1 in results_df.columns and p2 in results_df.columns:
                                pivot = results_df.pivot_table(
                                    index=p1, columns=p2,
                                    values="mean_test_score", aggfunc="mean"
                                )
                                heat = px.imshow(pivot, text_auto=".3f",
                                                 color_continuous_scale="Viridis",
                                                 title="CV Score Heatmap (param grid)")
                                st.plotly_chart(plotly_dark(heat, 450), use_container_width=True)
                        except:
                            pass

                except Exception as e:
                    st.error(f"Tuning error: {e}")
    else:
        st.info("No parameter grid available for this model.")

    st.write("")
    if st.button("Back to Metrics", key="tune_back"):
        st.session_state.step = 8
        st.rerun()

def _get_old_predictions(X_te, y_te, problem):
    try:
        pred = st.session_state.model.predict(X_te)
        if problem == "Classification":
            from sklearn.metrics import accuracy_score
            return accuracy_score(y_te, pred)
        else:
            from sklearn.metrics import r2_score
            return r2_score(y_te, pred)
    except:
        return 0.0

def _get_param_grid(mname, problem):
    if "Logistic" in mname:
        return {"C": [0.01, 0.1, 1, 10, 100], "solver": ["lbfgs","liblinear"]}
    elif "SVM" in mname and problem == "Classification":
        return {"C": [0.1, 1, 10], "kernel": ["rbf","linear","poly"], "gamma": ["scale","auto"]}
    elif "SVR" in mname:
        return {"C": [0.1, 1, 10], "kernel": ["rbf","linear"], "epsilon": [0.1, 0.5, 1.0]}
    elif "Random Forest" in mname and problem == "Classification":
        return {"n_estimators": [50,100,200], "max_depth": [5,10,20,None], "min_samples_split": [2,5,10]}
    elif "Random Forest" in mname:
        return {"n_estimators": [50,100,200], "max_depth": [5,10,20,None], "min_samples_split": [2,5]}
    elif "Linear" in mname:
        return {}
    elif "Ridge" in mname:
        return {"alpha": [0.01, 0.1, 1, 10, 100]}
    elif "KNN" in mname or "K-Nearest" in mname:
        return {"n_neighbors": [3,5,7,11,15], "metric": ["euclidean","manhattan"]}
    elif "Gradient" in mname:
        return {"n_estimators": [50,100,200], "learning_rate": [0.01,0.1,0.2], "max_depth": [3,5,7]}
    return {}

def _fresh_model(mname, problem):
    from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge
    from sklearn.svm import SVC, SVR
    from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                                   GradientBoostingClassifier, GradientBoostingRegressor)
    from sklearn.neighbors import KNeighborsClassifier

    if "Logistic" in mname:         return LogisticRegression(max_iter=1000, random_state=42)
    if "SVM" in mname and problem=="Classification": return SVC(probability=True, random_state=42)
    if "SVR" in mname:               return SVR()
    if "Random Forest" in mname and problem=="Classification": return RandomForestClassifier(random_state=42, n_jobs=-1)
    if "Random Forest" in mname:     return RandomForestRegressor(random_state=42, n_jobs=-1)
    if "Linear Regression" in mname: return LinearRegression()
    if "Ridge" in mname:             return Ridge()
    if "KNN" in mname or "K-Nearest" in mname: return KNeighborsClassifier()
    if "Gradient" in mname and problem=="Classification": return GradientBoostingClassifier(random_state=42)
    if "Gradient" in mname:          return GradientBoostingRegressor(random_state=42)
    return None

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    render_hero()
    render_pipeline_stepper()
    st.divider()

    step = st.session_state.step
    STEP_FNS = [
        step_problem_type,
        step_input_data,
        step_eda,
        step_engineering,
        step_feature_selection,
        step_split,
        step_model_selection,
        step_training,
        step_metrics,
        step_tuning,
    ]

    if 0 <= step < len(STEP_FNS):
        STEP_FNS[step]()
    else:
        st.error("Invalid step")

    with st.sidebar:
        st.markdown("## Navigation")
        for i, (icon, label, num) in enumerate(STEPS):
            cur = st.session_state.step
            is_cur = i == cur
            is_done = i < cur
            suffix = "Done" if is_done else ("Current" if is_cur else "Locked")
            label_text = f"{icon} {num}. {label} [{suffix}]"
            if st.button(label_text, key=f"nav_{i}",
                          disabled=(i > cur + 1),
                          use_container_width=True):
                st.session_state.step = i
                st.rerun()

        st.divider()
        if st.session_state.problem_type:
            st.markdown(f"**Problem:** `{st.session_state.problem_type}`")
        if st.session_state.df is not None:
            df = st.session_state.df
            st.markdown(f"**Data:** `{df.shape[0]:,} x {df.shape[1]}`")
        if st.session_state.target_col:
            st.markdown(f"**Target:** `{st.session_state.target_col}`")
        if st.session_state.model_name:
            st.markdown(f"**Model:** `{st.session_state.model_name}`")
        if st.session_state.kfold_results:
            res = st.session_state.kfold_results
            st.markdown(f"**CV Score:** `{res['scores'].mean():.4f}`")

        st.divider()
        if st.button("Reset Pipeline", key="reset_all", type="secondary"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

if __name__ == "__main__":
    main()