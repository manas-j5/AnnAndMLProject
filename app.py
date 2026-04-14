"""
=============================================================
  Titanic ML Dashboard  ·  Streamlit Cloud Ready
  Dataset : titanic_custom_3000x24_generated.csv
  Models  : Decision Tree · k-NN · Naïve Bayes · K-Means · PCA
=============================================================
"""

import os
import traceback
import warnings
warnings.filterwarnings("ignore")

# ── Core libs ──────────────────────────────────────────────
import streamlit as st
import pandas as pd
import numpy as np

# ── Plotting ───────────────────────────────────────────────
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Sklearn ────────────────────────────────────────────────
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

# ══════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be first Streamlit call)
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Titanic ML Dashboard",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
# GLOBAL CSS
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Root palette ── */
:root {
  --bg:        #0d1117;
  --card:      #161b27;
  --card2:     #1e2639;
  --a1:        #6366f1;
  --a2:        #8b5cf6;
  --a3:        #06b6d4;
  --a4:        #10b981;
  --a5:        #f59e0b;
  --tw:        #ffffff;
  --ts:        #c9d1e0;
  --tm:        #8892a4;
  --bord:      rgba(99,102,241,0.30);
  --glow:      0 0 24px rgba(99,102,241,0.35);
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg) !important;
    color: var(--tw) !important;
}

/* Hide default Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }

/* ── Hero ── */
.hero {
    background: linear-gradient(135deg,#0f172a 0%,#1e1b4b 50%,#0f172a 100%);
    border: 1px solid var(--bord);
    border-radius: 20px;
    padding: 2.2rem 3rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
    box-shadow: var(--glow);
}
.hero::before {
    content:'';
    position:absolute; top:-50%; left:-50%; width:200%; height:200%;
    background: radial-gradient(circle at 30% 50%,rgba(99,102,241,.08) 0%,transparent 60%),
                radial-gradient(circle at 70% 50%,rgba(139,92,246,.08) 0%,transparent 60%);
    pointer-events:none;
}
.hero-title {
    font-size: 2.5rem; font-weight: 800; color:#ffffff !important;
    text-shadow: 0 0 30px rgba(139,92,246,.6);
    margin:0; line-height:1.15;
}
.hero-title .accent {
    background: linear-gradient(135deg,#818cf8,#c084fc);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text;
}
.hero-sub { color:#b0bdd0 !important; font-size:1rem; margin-top:.5rem; }

/* ── Section card ── */
.card {
    background: var(--card);
    border: 1px solid var(--bord);
    border-radius: 16px;
    padding: 1.6rem 2rem;
    margin-bottom: 1.4rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 4px 24px rgba(0,0,0,.3);
}
.card::before {
    content:''; position:absolute; top:0;left:0;right:0; height:3px;
    background:linear-gradient(90deg,var(--a1),var(--a2),var(--a3));
    border-radius:16px 16px 0 0;
}
.card-title {
    font-size:1.25rem; font-weight:800; color:#ffffff !important;
    display:flex; align-items:center; gap:.5rem;
    margin-bottom:1rem;
}

/* ── Metric grid ── */
.mg { display:flex; gap:.9rem; flex-wrap:wrap; margin:.6rem 0 1rem; }
.mc {
    flex:1 1 110px; background:var(--card2); border:1px solid var(--bord);
    border-radius:12px; padding:.9rem 1rem; text-align:center;
    transition:transform .2s;
}
.mc:hover { transform:translateY(-2px); }
/* Metric cards are on DARK background → keep light/white text */
.mv { font-size:1.5rem; font-weight:800; color:#a5b4fc !important; font-family:'JetBrains Mono',monospace; }
.ml { font-size:.7rem; color:#8892a4 !important; font-weight:600; text-transform:uppercase;
      letter-spacing:.7px; margin-top:.25rem; }

/* ────────────────────────────────────────────────────────
   STATUS PILLS — coloured backgrounds → BLACK text
   ──────────────────────────────────────────────────────── */

/* SUCCESS green → BLACK text */
.pill-s {
    background: #d1fae5;
    border: 1.5px solid #10b981;
    border-radius: 10px;
    padding: .7rem 1.1rem;
    color: #000000 !important;
    font-weight: 700;
    margin: .4rem 0;
}

/* WARNING amber/yellow → BLACK text */
.pill-w {
    background: #fef3c7;
    border: 1.5px solid #f59e0b;
    border-radius: 10px;
    padding: .7rem 1.1rem;
    color: #000000 !important;
    font-weight: 700;
    margin: .4rem 0;
}

/* ERROR red → BLACK text */
.pill-e {
    background: #fee2e2;
    border: 1.5px solid #ef4444;
    border-radius: 10px;
    padding: .7rem 1.1rem;
    color: #000000 !important;
    font-weight: 700;
    margin: .4rem 0;
}

/* INFO purple → BLACK text */
.pill-i {
    background: #ede9fe;
    border: 1.5px solid #6366f1;
    border-radius: 10px;
    padding: .7rem 1.1rem;
    color: #000000 !important;
    font-weight: 700;
    margin: .4rem 0;
}

/* ── Table (dark header → WHITE text) ── */
.stDataFrame thead tr th { background:#1e2639 !important; color:#ffffff !important; font-weight:700 !important; }
.stDataFrame tbody tr td { color:#c9d1e0 !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg,#6366f1,#8b5cf6) !important;
    color: #fff !important; border:none !important; border-radius:10px !important;
    font-weight:600 !important; padding:.5rem 1.3rem !important;
    transition:all .3s !important; box-shadow:0 4px 14px rgba(99,102,241,.4) !important;
}
.stButton > button:hover { transform:translateY(-2px) !important; box-shadow:0 6px 22px rgba(99,102,241,.6) !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background:var(--card) !important;
    border-right: 1px solid var(--bord) !important;
}
/* Sidebar is DARK → all children WHITE */
[data-testid="stSidebar"] * { color: #ffffff !important; }

/* ── Headings (dark app background → WHITE) ── */
h1,h2,h3,h4 { color:#ffffff !important; font-weight:800 !important; }
.stMarkdown p { color: #c9d1e0 !important; }
.stMarkdown strong { color:#ffffff !important; }

/* Form labels in sidebar (dark) → WHITE */
.stRadio label, .stSelectbox label, .stSlider label,
.stCheckbox label, .stNumberInput label { color: #c9d1e0 !important; }

/* Tab labels */
.stTabs [data-baseweb="tab"] { color: #c9d1e0 !important; }
.stTabs [aria-selected="true"] { color: #a5b4fc !important; font-weight:700 !important; }

/* Scrollbar */
::-webkit-scrollbar { width:6px; height:6px; }
::-webkit-scrollbar-track { background:var(--bg); }
::-webkit-scrollbar-thumb { background:var(--a1); border-radius:4px; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════
DATASET_FILE = "titanic_custom_3000x24_generated.csv"

# Columns to drop (non-informative / leaky / text IDs)
DROP_COLS = ["PassengerId", "Name", "Ticket", "Cabin"]

# Target
TARGET = "Survived"

# Categorical columns to label-encode
CAT_COLS = ["Sex", "Embarked", "Title", "Deck", "AgeBin", "FareBin"]

PLOTLY_DARK = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(17,24,39,0.8)",
    font=dict(color="#94a3b8", family="Inter"),
    xaxis=dict(gridcolor="rgba(99,102,241,0.15)", zerolinecolor="rgba(99,102,241,0.2)"),
    yaxis=dict(gridcolor="rgba(99,102,241,0.15)", zerolinecolor="rgba(99,102,241,0.2)"),
)
CSEQ = px.colors.qualitative.Bold

# ══════════════════════════════════════════════════════════════
# HELPER UTILITIES
# ══════════════════════════════════════════════════════════════
def pill(msg: str, kind: str = "i"):
    """Render a colored status pill. kind: s=success, w=warn, e=error, i=info"""
    cls = {"s": "pill-s", "w": "pill-w", "e": "pill-e", "i": "pill-i"}.get(kind, "pill-i")
    st.markdown(f'<div class="{cls}">{msg}</div>', unsafe_allow_html=True)

def metric_grid(items: list):
    """Render a row of metric cards. items = [(label, value), ...]"""
    html = '<div class="mg">'
    for label, val in items:
        html += f'<div class="mc"><div class="mv">{val}</div><div class="ml">{label}</div></div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)

def card_header(icon: str, title: str):
    st.markdown(f'<div class="card-title">{icon} {title}</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# DATA LOADING & PREPROCESSING
# ══════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_raw_data(path: str) -> pd.DataFrame:
    """Load CSV; works with both local and Streamlit Cloud paths."""
    try:
        df = pd.read_csv(path)
        return df
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. "
            "Make sure 'titanic_custom_3000x24_generated.csv' is in the same "
            "directory as app.py and committed to your GitHub repository."
        )

@st.cache_data(show_spinner=False)
def preprocess(df: pd.DataFrame):
    """
    Full preprocessing pipeline:
    1. Drop non-useful columns
    2. Handle missing values (Cabin has 766 NaNs — already handled by HasCabin/CabinKnown)
    3. Label-encode categorical columns
    4. Return X (features), y (target), feature_names, le_maps
    """
    df = df.copy()

    # 1. Drop non-informative columns
    existing_drop = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=existing_drop)

    # 2. Fill remaining NaNs — pandas 3.0 compatible (no inplace on column level)
    num_cols = df.select_dtypes(include="number").columns.tolist()
    str_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) == "str"]

    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    for col in str_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # 3. Label-encode categorical string columns
    le_maps = {}
    for col in CAT_COLS:
        if col in df.columns and (df[col].dtype == object or str(df[col].dtype) == "str"):
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            le_maps[col] = le

    # 4. Separate X and y
    y = df[TARGET].values.astype(int)   # 0 = Not survived, 1 = Survived
    X = df.drop(columns=[TARGET]).select_dtypes(include="number")
    feature_names = X.columns.tolist()
    X = X.values.astype(float)

    return X, y, feature_names, le_maps, df

# ══════════════════════════════════════════════════════════════
# MODEL TRAINING
# ══════════════════════════════════════════════════════════════
def get_model(name: str, params: dict):
    """Instantiate the chosen model with given hyperparameters."""
    if name == "Decision Tree":
        return DecisionTreeClassifier(**params, random_state=42)
    elif name == "K-Nearest Neighbors":
        return KNeighborsClassifier(**params)
    elif name == "Naïve Bayes":
        return GaussianNB()
    return None

def train_and_evaluate(X_train, X_test, y_train, y_test, model):
    """Train model and return metrics dict + predictions."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_train_pred = model.predict(X_train)
    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1 Score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "Train Acc": round(accuracy_score(y_train, y_train_pred), 4),
    }
    return metrics, y_pred, model

def train_all_models(X_train, X_test, y_train, y_test,
                     X_train_norm, X_test_norm):
    """Train DT, k-NN (normalized), NB and return comparison dict."""
    results = {}

    # Decision Tree
    dt = DecisionTreeClassifier(max_depth=5, random_state=42)
    m, p, fitted = train_and_evaluate(X_train, X_test, y_train, y_test, dt)
    results["Decision Tree"] = {"metrics": m, "y_pred": p, "model": fitted}

    # k-NN (using normalized data)
    knn = KNeighborsClassifier(n_neighbors=7, weights="distance")
    m, p, fitted = train_and_evaluate(X_train_norm, X_test_norm, y_train, y_test, knn)
    results["K-Nearest Neighbors"] = {"metrics": m, "y_pred": p, "model": fitted}

    # Naïve Bayes
    nb = GaussianNB()
    m, p, fitted = train_and_evaluate(X_train, X_test, y_train, y_test, nb)
    results["Naïve Bayes"] = {"metrics": m, "y_pred": p, "model": fitted}

    return results

# ══════════════════════════════════════════════════════════════
# VISUALIZATION HELPERS
# ══════════════════════════════════════════════════════════════
def plot_confusion_matrix(y_true, y_pred, title: str = "Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Not Survived (0)", "Survived (1)"]
    fig = px.imshow(
        cm, text_auto=True,
        x=labels, y=labels,
        color_continuous_scale=[[0, "#1e1b4b"], [0.5, "#6366f1"], [1, "#22d3ee"]],
        title=title, template="plotly_dark",
        labels=dict(x="Predicted", y="Actual", color="Count"),
    )
    fig.update_layout(**PLOTLY_DARK, height=380)
    return fig

def plot_pca_2d(X, y, title="PCA – 2D Projection"):
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    Xp = pca.fit_transform(X_sc)
    var = pca.explained_variance_ratio_
    df_pca = pd.DataFrame({
        "PC1": Xp[:, 0], "PC2": Xp[:, 1],
        "Survived": ["Survived" if v == 1 else "Not Survived" for v in y],
    })
    fig = px.scatter(
        df_pca, x="PC1", y="PC2", color="Survived",
        color_discrete_map={"Survived": "#10b981", "Not Survived": "#ef4444"},
        title=f"{title}  (PC1={var[0]:.1%}, PC2={var[1]:.1%})",
        template="plotly_dark", opacity=0.7,
    )
    fig.update_layout(**PLOTLY_DARK)
    return fig, var

def plot_kmeans(X, n_clusters=3, title="K-Means Clustering (PCA 2D)"):
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X_sc)
    pca = PCA(n_components=2, random_state=42)
    Xp = pca.fit_transform(X_sc)
    df_km = pd.DataFrame({"PC1": Xp[:, 0], "PC2": Xp[:, 1],
                           "Cluster": [f"Cluster {l}" for l in labels]})
    fig = px.scatter(
        df_km, x="PC1", y="PC2", color="Cluster",
        color_discrete_sequence=CSEQ,
        title=title, template="plotly_dark", opacity=0.7,
    )
    # Centroids in PCA space
    centers_pca = pca.transform(km.cluster_centers_)
    fig.add_trace(go.Scatter(
        x=centers_pca[:, 0], y=centers_pca[:, 1],
        mode="markers", name="Centroids",
        marker=dict(symbol="x", size=14, color="white",
                    line=dict(color="#f59e0b", width=2)),
    ))
    fig.update_layout(**PLOTLY_DARK)
    return fig, km

def plot_scree(X):
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    pca = PCA(random_state=42)
    pca.fit(X_sc)
    n = min(15, X_sc.shape[1])
    ev = pca.explained_variance_ratio_[:n] * 100
    cum = np.cumsum(ev)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Bar(x=[f"PC{i+1}" for i in range(n)], y=ev,
                          name="Individual %",
                          marker=dict(color="rgba(99,102,241,0.75)")))
    fig.add_trace(go.Scatter(x=[f"PC{i+1}" for i in range(n)], y=cum,
                              name="Cumulative %", mode="lines+markers",
                              line=dict(color="#c084fc", width=2.5),
                              marker=dict(size=7)), secondary_y=True)
    fig.update_layout(title="Scree Plot – Explained Variance", template="plotly_dark",
                      **PLOTLY_DARK)
    fig.update_yaxes(title_text="Individual %", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative %", secondary_y=True)
    return fig

def plot_feature_importance(model, feature_names, title="Feature Importances"):
    if not hasattr(model, "feature_importances_"):
        return None
    fi = pd.DataFrame({"Feature": feature_names,
                        "Importance": model.feature_importances_}
                       ).sort_values("Importance", ascending=True)
    fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                 color="Importance",
                 color_continuous_scale=[[0, "#4c1d95"], [1, "#06b6d4"]],
                 title=title, template="plotly_dark")
    fig.update_layout(**PLOTLY_DARK)
    return fig

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center;padding:1rem 0 .5rem;">
          <div style="font-size:2.5rem">🚢</div>
          <div style="font-size:1.1rem;font-weight:800;color:#fff;">Titanic ML</div>
          <div style="font-size:.75rem;color:#8892a4;">Dashboard v2.0</div>
        </div>
        """, unsafe_allow_html=True)
        st.divider()

        st.markdown("**📌 Navigation**")
        sections = [
            "🏠 Overview & Dataset",
            "🔍 Exploratory Analysis",
            "🤖 Train & Compare Models",
            "📊 Performance Metrics",
            "🧬 PCA Visualization",
            "🔵 K-Means Clustering",
        ]
        choice = st.radio("Go to section", sections, key="nav", label_visibility="collapsed")

        st.divider()
        st.markdown("**⚙️ Global Settings**")
        test_size = st.slider("Test set size (%)", 10, 40, 20, key="test_size") / 100
        random_state = st.number_input("Random state", 0, 999, 42, key="rnd")

        st.divider()
        st.markdown("**🤖 Model Config**")
        model_choice = st.selectbox(
            "Active model (Train tab)",
            ["Decision Tree", "K-Nearest Neighbors", "Naïve Bayes"],
            key="model_choice",
        )
        # Per-model hyper-params
        params = {}
        if model_choice == "Decision Tree":
            params["max_depth"] = st.slider("Max depth", 1, 20, 5, key="dt_depth")
            params["min_samples_split"] = st.slider("Min samples split", 2, 20, 2, key="dt_mss")
        elif model_choice == "K-Nearest Neighbors":
            params["n_neighbors"] = st.slider("K neighbors", 1, 30, 7, key="knn_k")
            params["weights"] = st.selectbox("Weights", ["uniform", "distance"], key="knn_w")
        # NB has no user-facing params

        st.divider()
        st.markdown("**🔵 K-Means Config**")
        n_clusters = st.slider("Number of clusters", 2, 8, 3, key="km_k")

        return {
            "choice": choice,
            "test_size": test_size,
            "random_state": int(random_state),
            "model_choice": model_choice,
            "model_params": params,
            "n_clusters": n_clusters,
        }

# ══════════════════════════════════════════════════════════════
# SECTION RENDERERS
# ══════════════════════════════════════════════════════════════

# ── Section 1: Overview & Dataset ───────────────────────────
def sec_overview(df_raw, X, y, feature_names):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    card_header("🏠", "Dataset Overview")

    metric_grid([
        ("Rows", f"{df_raw.shape[0]:,}"),
        ("Columns", f"{df_raw.shape[1]}"),
        ("Features Used", f"{len(feature_names)}"),
        ("Survivors", f"{int(y.sum()):,}"),
        ("Non-Survivors", f"{int((y == 0).sum()):,}"),
        ("Survival Rate", f"{y.mean()*100:.1f}%"),
        ("Missing Values", f"{df_raw.isnull().sum().sum()}"),
    ])

    pill("✅ Dataset loaded successfully — no critical missing values in modelling features.", "s")

    st.markdown("**Preview (first 10 rows of raw data)**")
    st.dataframe(df_raw.head(10), use_container_width=True)

    st.markdown("**Feature list used for modelling**")
    cols = st.columns(4)
    for i, f in enumerate(feature_names):
        cols[i % 4].markdown(f"• `{f}`")

    st.markdown("</div>", unsafe_allow_html=True)

# ── Section 2: EDA ───────────────────────────────────────────
def sec_eda(df_raw):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    card_header("🔍", "Exploratory Data Analysis")

    t1, t2, t3, t4 = st.tabs(["Distribution", "Survival by Feature", "Correlation", "Missing Values"])

    num_cols = df_raw.select_dtypes(include="number").columns.tolist()
    num_cols_no_target = [c for c in num_cols if c != TARGET and c != "PassengerId"]

    with t1:
        feat = st.selectbox("Select feature", num_cols_no_target, key="eda_feat")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df_raw, x=feat, nbins=40,
                               color_discrete_sequence=["#6366f1"],
                               marginal="box", template="plotly_dark",
                               title=f"Distribution – {feat}")
            fig.update_layout(**PLOTLY_DARK)
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig2 = px.box(df_raw, x=df_raw[TARGET].map({0:"Not Survived",1:"Survived"}),
                          y=feat, color=df_raw[TARGET].map({0:"Not Survived",1:"Survived"}),
                          color_discrete_map={"Survived":"#10b981","Not Survived":"#ef4444"},
                          template="plotly_dark", title=f"{feat} by Survival")
            fig2.update_layout(**PLOTLY_DARK)
            st.plotly_chart(fig2, use_container_width=True)

    with t2:
        # Survival rate by categorical features
        for cat in ["Sex", "Pclass", "Embarked"]:
            if cat in df_raw.columns:
                grp = df_raw.groupby(cat)[TARGET].mean().reset_index()
                grp.columns = [cat, "Survival Rate"]
                fig = px.bar(grp, x=cat, y="Survival Rate",
                             color="Survival Rate",
                             color_continuous_scale=[[0,"#ef4444"],[1,"#10b981"]],
                             template="plotly_dark", title=f"Survival Rate by {cat}",
                             text=grp["Survival Rate"].apply(lambda x: f"{x:.1%}"))
                fig.update_layout(**PLOTLY_DARK)
                st.plotly_chart(fig, use_container_width=True)

    with t3:
        corr_cols = [c for c in num_cols if c not in ["PassengerId"]]
        corr = df_raw[corr_cols].corr()
        fig = px.imshow(corr, text_auto=".2f", aspect="auto",
                        color_continuous_scale=[[0,"#1e1b4b"],[0.5,"#7c3aed"],[1,"#f0abfc"]],
                        template="plotly_dark", title="Pearson Correlation Heatmap")
        fig.update_layout(**PLOTLY_DARK, height=600)
        st.plotly_chart(fig, use_container_width=True)

    with t4:
        miss = df_raw.isnull().sum().reset_index()
        miss.columns = ["Column", "Missing Count"]
        miss["Missing %"] = (miss["Missing Count"] / len(df_raw) * 100).round(2)
        miss = miss[miss["Missing Count"] > 0]
        if miss.empty:
            pill("✅ No missing values in the dataset!", "s")
        else:
            fig = px.bar(miss, x="Column", y="Missing %", color="Missing %",
                         color_continuous_scale=[[0,"#6366f1"],[1,"#ef4444"]],
                         template="plotly_dark", title="Missing Values by Column")
            fig.update_layout(**PLOTLY_DARK)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(miss, use_container_width=True)
        pill("ℹ️ Cabin column has missing values — handled via HasCabin/CabinKnown engineered features.", "i")

    st.markdown("</div>", unsafe_allow_html=True)

# ── Section 3: Train & Compare ───────────────────────────────
def sec_train(X, y, feature_names, cfg):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    card_header("🤖", "Model Training")

    model_name = cfg["model_choice"]
    params = cfg["model_params"]
    test_size = cfg["test_size"]
    rs = cfg["random_state"]

    pill(f"ℹ️  Selected model: <strong>{model_name}</strong> · Test size: {test_size*100:.0f}% · Random state: {rs}", "i")

    # Scale for k-NN
    scaler_norm = MinMaxScaler()
    X_norm = scaler_norm.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=rs, stratify=y
    )
    X_train_norm, X_test_norm, _, _ = train_test_split(
        X_norm, y, test_size=test_size, random_state=rs, stratify=y
    )

    if st.button("🚀 Train Selected Model", key="train_single"):
        with st.spinner("Training…"):
            model = get_model(model_name, params)
            X_tr = X_train_norm if model_name == "K-Nearest Neighbors" else X_train
            X_te = X_test_norm  if model_name == "K-Nearest Neighbors" else X_test
            metrics, y_pred, trained_model = train_and_evaluate(X_tr, X_te, y_train, y_test, model)
            st.session_state["last_train"] = {
                "model_name": model_name, "metrics": metrics,
                "y_pred": y_pred, "y_test": y_test, "model": trained_model,
                "feature_names": feature_names,
            }
        pill("✅ Training complete!", "s")

    if "last_train" in st.session_state:
        r = st.session_state["last_train"]
        m = r["metrics"]
        metric_grid([
            ("Accuracy",   f"{m['Accuracy']:.4f}"),
            ("Precision",  f"{m['Precision']:.4f}"),
            ("Recall",     f"{m['Recall']:.4f}"),
            ("F1 Score",   f"{m['F1 Score']:.4f}"),
            ("Train Acc",  f"{m['Train Acc']:.4f}"),
        ])

        # Confusion matrix
        fig_cm = plot_confusion_matrix(r["y_test"], r["y_pred"],
                                        f"Confusion Matrix — {r['model_name']}")
        st.plotly_chart(fig_cm, use_container_width=True)

        # Feature importance (Decision Tree only)
        if r["model_name"] == "Decision Tree":
            fig_fi = plot_feature_importance(r["model"], r["feature_names"])
            if fig_fi:
                st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ── Section 4: Performance Metrics (All Models) ─────────────
def sec_metrics(X, y, cfg):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    card_header("📊", "All-Model Performance Comparison")

    test_size = cfg["test_size"]
    rs = cfg["random_state"]

    pill("This section trains Decision Tree, k-NN, and Naïve Bayes simultaneously and compares them.", "i")

    if st.button("🔄 Compare All Models", key="compare_all"):
        with st.spinner("Training all three models…"):
            scaler_norm = MinMaxScaler()
            X_norm = scaler_norm.fit_transform(X)

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=rs, stratify=y
            )
            X_train_norm, X_test_norm, _, _ = train_test_split(
                X_norm, y, test_size=test_size, random_state=rs, stratify=y
            )

            results = train_all_models(X_train, X_test, y_train, y_test,
                                        X_train_norm, X_test_norm)
            st.session_state["all_results"] = {
                "results": results, "y_test": y_test
            }
        pill("✅ All models trained!", "s")

    if "all_results" in st.session_state:
        data = st.session_state["all_results"]
        results = data["results"]
        y_test = data["y_test"]

        # Build comparison table
        rows = []
        for name, info in results.items():
            m = info["metrics"]
            rows.append({
                "Model": name,
                "Accuracy":  m["Accuracy"],
                "Precision": m["Precision"],
                "Recall":    m["Recall"],
                "F1 Score":  m["F1 Score"],
                "Train Acc": m["Train Acc"],
            })
        comp_df = pd.DataFrame(rows).set_index("Model")
        st.markdown("**📋 Metrics Comparison Table**")
        st.dataframe(
            comp_df.style
                .format("{:.4f}")
                .background_gradient(cmap="RdYlGn", axis=0),
            use_container_width=True
        )

        # Bar chart comparison
        fig = go.Figure()
        metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1 Score"]
        colors = ["#6366f1", "#10b981", "#f59e0b", "#c084fc"]
        model_names = list(results.keys())
        for metric, color in zip(metrics_to_plot, colors):
            fig.add_trace(go.Bar(
                name=metric,
                x=model_names,
                y=[results[m]["metrics"][metric] for m in model_names],
                marker_color=color,
                text=[f"{results[m]['metrics'][metric]:.4f}" for m in model_names],
                textposition="outside",
            ))
        fig.update_layout(
            title="Model Comparison — All Metrics",
            barmode="group", template="plotly_dark",
            **PLOTLY_DARK, yaxis_range=[0, 1.12],
            legend=dict(bgcolor="rgba(0,0,0,0)")
        )
        st.plotly_chart(fig, use_container_width=True)

        # Individual confusion matrices
        st.markdown("**Confusion Matrices**")
        cols = st.columns(3)
        for idx, (name, info) in enumerate(results.items()):
            with cols[idx]:
                st.markdown(f"<div style='text-align:center;font-weight:700;color:#a5b4fc;margin-bottom:.5rem'>{name}</div>",
                            unsafe_allow_html=True)
                fig_cm = plot_confusion_matrix(y_test, info["y_pred"], name)
                st.plotly_chart(fig_cm, use_container_width=True)

        # Cross-validation scores
        st.markdown("**5-Fold Cross-Validation Scores**")
        X_train_all, X_test_all, y_train_all, _ = train_test_split(
            X, y, test_size=test_size, random_state=rs, stratify=y
        )
        cv_rows = []
        for name, info in results.items():
            X_cv = X_train_all
            m = info["model"]
            cv_scores = cross_val_score(m, X_train_all, y_train_all, cv=5, scoring="accuracy")
            cv_rows.append({
                "Model": name,
                "CV Mean": round(cv_scores.mean(), 4),
                "CV Std":  round(cv_scores.std(), 4),
                "CV Min":  round(cv_scores.min(), 4),
                "CV Max":  round(cv_scores.max(), 4),
            })
        cv_df = pd.DataFrame(cv_rows).set_index("Model")
        st.dataframe(cv_df.style.format("{:.4f}").background_gradient(cmap="Blues", axis=0),
                      use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ── Section 5: PCA ───────────────────────────────────────────
def sec_pca(X, y, feature_names):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    card_header("🧬", "PCA — Principal Component Analysis")

    c1, c2 = st.columns(2)
    with c1:
        n_comp = st.slider("PCA components (for 2D/3D viz)", 2, 3, 2, key="pca_n")
    with c2:
        pca_samples = st.slider("Max samples to plot", 500, 3000, 1500, 500, key="pca_s")

    # 2D scatter
    fig_pca, var = plot_pca_2d(X[:pca_samples], y[:pca_samples])
    st.plotly_chart(fig_pca, use_container_width=True)

    metric_grid([
        ("PC1 Variance", f"{var[0]:.1%}"),
        ("PC2 Variance", f"{var[1]:.1%}"),
        ("Total (2 PC)", f"{(var[0]+var[1]):.1%}"),
    ])

    # Scree plot
    st.markdown("**Scree Plot — Explained Variance per Component**")
    fig_scree = plot_scree(X)
    st.plotly_chart(fig_scree, use_container_width=True)

    # Loading heatmap (first 10 features)
    st.markdown("**PCA Component Loadings**")
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    pca_full = PCA(n_components=min(5, X.shape[1]), random_state=42)
    pca_full.fit(X_sc)
    loadings = pd.DataFrame(
        pca_full.components_[:5].T,
        index=feature_names,
        columns=[f"PC{i+1}" for i in range(pca_full.n_components_)]
    )
    fig_load = px.imshow(
        loadings, text_auto=".2f", aspect="auto",
        color_continuous_scale=[[0,"#1e1b4b"],[0.5,"#7c3aed"],[1,"#f0abfc"]],
        template="plotly_dark", title="PCA Loadings Heatmap"
    )
    fig_load.update_layout(**PLOTLY_DARK, height=max(400, len(feature_names)*22))
    st.plotly_chart(fig_load, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ── Section 6: K-Means ───────────────────────────────────────
def sec_kmeans(X, y, cfg):
    st.markdown('<div class="card">', unsafe_allow_html=True)
    card_header("🔵", "K-Means Clustering")

    n_clusters = cfg["n_clusters"]
    pill(f"ℹ️  K-Means is unsupervised. Using k = {n_clusters} clusters (PCA 2D for visualization).", "i")

    if st.button("🚀 Run K-Means", key="run_km"):
        with st.spinner("Clustering…"):
            fig_km, km = plot_kmeans(X, n_clusters,
                                      f"K-Means (k={n_clusters}) — PCA 2D Projection")
            st.session_state["kmeans_fig"] = fig_km
            st.session_state["kmeans_model"] = km

    if "kmeans_fig" in st.session_state:
        st.plotly_chart(st.session_state["kmeans_fig"], use_container_width=True)

        # Elbow curve
        st.markdown("**Elbow Curve — Inertia vs. K**")
        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)
        ks = range(2, 11)
        inertias = [KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_sc).inertia_ for k in ks]
        fig_elbow = go.Figure()
        fig_elbow.add_trace(go.Scatter(
            x=list(ks), y=inertias, mode="lines+markers",
            line=dict(color="#6366f1", width=2.5),
            marker=dict(size=8, color="#c084fc"),
            name="Inertia"
        ))
        fig_elbow.add_vline(x=n_clusters, line_dash="dash", line_color="#f59e0b",
                             annotation_text=f"Current k={n_clusters}")
        fig_elbow.update_layout(title="Elbow Curve", xaxis_title="K",
                                  yaxis_title="Inertia", template="plotly_dark",
                                  **PLOTLY_DARK)
        st.plotly_chart(fig_elbow, use_container_width=True)

        # Cluster vs actual survival
        km = st.session_state["kmeans_model"]
        scaler2 = StandardScaler()
        labels = km.predict(scaler2.fit_transform(X))
        cross_tab = pd.crosstab(labels, y,
                                  rownames=["Cluster"],
                                  colnames=["Survived"])
        cross_tab.columns = ["Not Survived (0)", "Survived (1)"]
        cross_tab.index = [f"Cluster {i}" for i in cross_tab.index]
        st.markdown("**Cluster vs. Actual Survival Label**")
        st.dataframe(cross_tab, use_container_width=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main():
    # ── Hero header ──────────────────────────────────────────
    st.markdown("""
    <div class="hero">
      <div class="hero-title">🚢 <span class="accent">Titanic ML</span> Dashboard</div>
      <div class="hero-sub">
        Decision Tree · K-Nearest Neighbors · Naïve Bayes · K-Means · PCA
        &nbsp;|&nbsp; 3 000 records · 24 columns · Binary Classification
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────
    cfg = render_sidebar()

    # ── Load & preprocess data (cached) ─────────────────────
    try:
        df_raw = load_raw_data(DATASET_FILE)
        X, y, feature_names, le_maps, df_proc = preprocess(df_raw)
    except Exception as e:
        st.error(f"**Data loading failed:** {e}")
        with st.expander("Full traceback"):
            st.code(traceback.format_exc())
        st.stop()

    # ── Route to section ──────────────────────────────────────
    nav = cfg["choice"]

    if nav == "🏠 Overview & Dataset":
        sec_overview(df_raw, X, y, feature_names)

    elif nav == "🔍 Exploratory Analysis":
        sec_eda(df_raw)

    elif nav == "🤖 Train & Compare Models":
        sec_train(X, y, feature_names, cfg)

    elif nav == "📊 Performance Metrics":
        sec_metrics(X, y, cfg)

    elif nav == "🧬 PCA Visualization":
        sec_pca(X, y, feature_names)

    elif nav == "🔵 K-Means Clustering":
        sec_kmeans(X, y, cfg)


if __name__ == "__main__":
    main()