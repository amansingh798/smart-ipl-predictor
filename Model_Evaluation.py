"""
pages/1_Model_Evaluation.py
---------------------------
Streamlit multi-page: in-app EDA and model evaluation dashboard.
Access via the sidebar after running: streamlit run app/streamlit_app.py
"""

import sys
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data_processing     import load_and_clean
from feature_engineering import FeatureStore, build_training_matrix
from model_training      import get_feature_importance

st.set_page_config(page_title="Model Evaluation", page_icon="📊", layout="wide")

# ── Dark plot theme ───────────────────────────────────────────────────────────
DARK  = "#0f1923"
MID   = "#1c2e3d"
GOLD  = "#f0c040"
TEAL  = "#3ecfcf"
GREEN = "#4ade80"
RED   = "#f87171"
GREY  = "#94a3b8"

plt.rcParams.update({
    "figure.facecolor": DARK, "axes.facecolor": MID,
    "axes.edgecolor":   GREY, "axes.labelcolor": GREY,
    "xtick.color":      GREY, "ytick.color":     GREY,
    "text.color":       "white", "grid.color":   "#2d3f52",
    "grid.linestyle":   "--",   "grid.alpha":    0.5,
})

st.markdown("""
<style>
.page-header {
    background: linear-gradient(135deg, #0f2027 0%, #203a43 100%);
    border-radius: 12px; padding: 1.5rem 2rem; margin-bottom: 1.5rem;
}
.page-header h2 {
    font-family: 'Rajdhani', sans-serif; color: #f0c040;
    font-size: 2rem; margin: 0;
}
.section-title { color: #f0c040; font-size: 1.2rem; font-weight: 700;
    border-bottom: 2px solid rgba(240,192,64,0.3); padding-bottom: 0.3rem; margin-bottom: 1rem; }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="page-header"><h2>📊 Model Evaluation Dashboard</h2></div>', unsafe_allow_html=True)


# ── Load (cached) ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_all():
    df    = load_and_clean(str(ROOT / "data" / "matches.csv"))
    store = FeatureStore.load(str(ROOT / "models" / "feature_store.pkl"))
    X, y  = build_training_matrix(df, store)
    lr    = joblib.load(ROOT / "models" / "logistic_regression.pkl")
    xgb   = joblib.load(ROOT / "models" / "xgboost.pkl")
    smry  = json.loads((ROOT / "models" / "training_summary.json").read_text())
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    return df, store, X, y, X_tr, X_te, y_tr, y_te, lr, xgb, smry

with st.spinner("Loading data and models…"):
    df, store, X, y, X_train, X_test, y_train, y_test, lr_model, xgb_model, summary = load_all()

# ── Top metrics ───────────────────────────────────────────────────────────────
st.markdown('<p class="section-title">🏆 Performance Summary</p>', unsafe_allow_html=True)
c1, c2, c3, c4, c5 = st.columns(5)
best = next(m for m in summary["models"] if m["model"] == summary["best_model"])
c1.metric("Best Model",  summary["best_model"].replace(" ", "\n"))
c2.metric("ROC AUC",     f"{best['roc_auc']:.4f}")
c3.metric("Accuracy",    f"{best['accuracy']:.4f}")
c4.metric("Log Loss",    f"{best['log_loss']:.4f}")
c5.metric("CV AUC",      f"{summary['cv_auc_mean']:.4f} ± {summary['cv_auc_std']:.4f}")

st.markdown("---")

# ── ROC + Calibration side by side ───────────────────────────────────────────
col_l, col_r = st.columns(2)

with col_l:
    st.markdown('<p class="section-title">📈 ROC Curves</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, name, color in [(lr_model, "Logistic Regression", TEAL), (xgb_model, "XGBoost", GOLD)]:
        fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
        ax.plot(fpr, tpr, color=color, linewidth=2.2, label=f"{name} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0,1],[0,1], "--", color=GREY, linewidth=1.2, label="Random")
    ax.legend(framealpha=0.15, fontsize=8); ax.yaxis.grid(True); ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    fig.patch.set_facecolor(DARK); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)

with col_r:
    st.markdown('<p class="section-title">🎯 Calibration Curves</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for model, name, color in [(lr_model, "Logistic Regression", TEAL), (xgb_model, "XGBoost", GOLD)]:
        fp, mp = calibration_curve(y_test, model.predict_proba(X_test)[:,1], n_bins=8)
        ax.plot(mp, fp, "o-", color=color, linewidth=2, markersize=5, label=name)
    ax.plot([0,1],[0,1],"--",color=GREY,linewidth=1.2,label="Perfect")
    ax.legend(framealpha=0.15, fontsize=8); ax.yaxis.grid(True); ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.set_xlabel("Mean Predicted Prob"); ax.set_ylabel("Fraction of Positives")
    fig.patch.set_facecolor(DARK); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)

st.markdown("---")

# ── Feature importance ────────────────────────────────────────────────────────
st.markdown('<p class="section-title">🔬 Feature Importance (XGBoost)</p>', unsafe_allow_html=True)
fi = get_feature_importance(
    model_path=str(ROOT / "models" / "xgboost.pkl"),
    feature_columns_path=str(ROOT / "models" / "feature_columns.json"),
)
fig, ax = plt.subplots(figsize=(10, 6))
top = fi.head(15)
colors = [GOLD if i == 0 else (TEAL if i < 5 else GREEN) for i in range(len(top))]
ax.barh(top["feature"][::-1], top["importance"][::-1], color=colors[::-1], edgecolor="none")
ax.set_xlabel("Importance"); ax.xaxis.grid(True); ax.set_axisbelow(True)
fig.patch.set_facecolor(DARK); fig.tight_layout()
st.pyplot(fig, use_container_width=True); plt.close(fig)

st.markdown("---")

# ── Confusion matrices ────────────────────────────────────────────────────────
st.markdown('<p class="section-title">🔢 Confusion Matrices</p>', unsafe_allow_html=True)
col1, col2 = st.columns(2)
for col, model, name in [(col1, lr_model, "Logistic Regression"), (col2, xgb_model, "XGBoost")]:
    with col:
        st.write(f"**{name}**")
        cm = confusion_matrix(y_test, model.predict(X_test))
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ConfusionMatrixDisplay(cm, display_labels=["Team2", "Team1"]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_facecolor(MID)
        for txt in ax.texts: txt.set_color("white")
        fig.patch.set_facecolor(DARK); fig.tight_layout()
        st.pyplot(fig); plt.close(fig)

st.markdown("---")

# ── Dataset overview ──────────────────────────────────────────────────────────
st.markdown('<p class="section-title">📦 Dataset Overview</p>', unsafe_allow_html=True)
col1, col2, col3 = st.columns(3)
col1.metric("Total Matches",   len(df))
col2.metric("Seasons",         df["season"].nunique())
col3.metric("Teams",           df["team1"].nunique() + df["team2"].nunique() - len(set(df["team1"]) & set(df["team2"])))

fig, ax = plt.subplots(figsize=(10, 3.5))
season_counts = df.groupby("season").size()
ax.bar(season_counts.index, season_counts.values, color=TEAL, edgecolor="none")
ax.set_xlabel("Season"); ax.set_ylabel("Matches"); ax.yaxis.grid(True); ax.set_axisbelow(True)
ax.set_title("Matches per Season", color=GOLD, fontweight="bold")
fig.patch.set_facecolor(DARK); fig.tight_layout()
st.pyplot(fig, use_container_width=True); plt.close(fig)

st.markdown("---")
st.markdown("""<p style='text-align:center;color:#555;font-size:0.8rem'>
    IPL Win Predictor · Evaluation Dashboard
</p>""", unsafe_allow_html=True)
