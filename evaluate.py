"""
evaluate.py
-----------
Exploratory Data Analysis + Model Evaluation report.
Generates a set of charts saved to reports/ and prints a console summary.

Run from project root:
    python evaluate.py
"""

import sys
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import joblib
from sklearn.metrics import roc_curve, auc, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from data_processing     import load_and_clean
from feature_engineering import FeatureStore, build_training_matrix
from model_training      import get_feature_importance

logging.basicConfig(level=logging.WARNING)

REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

DARK  = "#0f1923"
MID   = "#1c2e3d"
GOLD  = "#f0c040"
TEAL  = "#3ecfcf"
GREEN = "#4ade80"
RED   = "#f87171"
GREY  = "#94a3b8"

plt.rcParams.update({
    "figure.facecolor": DARK,
    "axes.facecolor":   MID,
    "axes.edgecolor":   GREY,
    "axes.labelcolor":  GREY,
    "xtick.color":      GREY,
    "ytick.color":      GREY,
    "text.color":       "white",
    "grid.color":       "#2d3f52",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
})


# ── Load everything ───────────────────────────────────────────────────────────
print("Loading data and models…")
df    = load_and_clean(str(ROOT / "data" / "matches.csv"))
store = FeatureStore.load(str(ROOT / "models" / "feature_store.pkl"))
X, y  = build_training_matrix(df, store)

lr_model  = joblib.load(ROOT / "models" / "logistic_regression.pkl")
xgb_model = joblib.load(ROOT / "models" / "xgboost.pkl")
summary   = json.loads((ROOT / "models" / "training_summary.json").read_text())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# ── 1. Dataset overview ───────────────────────────────────────────────────────
def plot_dataset_overview():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Dataset Overview", fontsize=16, fontweight="bold", color=GOLD, y=1.02)
    fig.patch.set_facecolor(DARK)

    # Matches per season
    ax = axes[0]
    season_counts = df.groupby("season").size()
    bars = ax.bar(season_counts.index, season_counts.values, color=TEAL, edgecolor="none")
    ax.set_title("Matches per Season", color=GOLD, fontweight="bold")
    ax.set_xlabel("Season"); ax.set_ylabel("Matches")
    ax.yaxis.grid(True); ax.set_axisbelow(True)

    # Team win counts
    ax = axes[1]
    win_counts = df["winner"].value_counts().head(10)
    colors = [GOLD if i == 0 else TEAL for i in range(len(win_counts))]
    ax.barh(win_counts.index[::-1], win_counts.values[::-1], color=colors[::-1], edgecolor="none")
    ax.set_title("Total Wins by Team", color=GOLD, fontweight="bold")
    ax.set_xlabel("Wins")
    ax.xaxis.grid(True); ax.set_axisbelow(True)

    # Venue usage
    ax = axes[2]
    venue_counts = df["venue"].value_counts()
    short_names = [v.split(" ")[0] + "…" if len(v) > 15 else v for v in venue_counts.index]
    ax.pie(
        venue_counts.values,
        labels=short_names,
        autopct="%1.0f%%",
        colors=plt.cm.tab10.colors[:len(venue_counts)],
        textprops={"fontsize": 7, "color": "white"},
        pctdistance=0.8,
    )
    ax.set_title("Venue Distribution", color=GOLD, fontweight="bold")

    fig.tight_layout()
    out = REPORTS_DIR / "1_dataset_overview.png"
    fig.savefig(out, bbox_inches="tight", dpi=150, facecolor=DARK)
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── 2. Team stats ─────────────────────────────────────────────────────────────
def plot_team_stats():
    team_data = []
    for team, stats in store.team_stats.items():
        team_data.append({
            "team": team.replace(" ", "\n"),
            "strength": stats["strength"],
            "recent_form": stats["recent_form"],
            "batting": stats["batting_score"],
            "bowling": stats["bowling_score"],
        })
    tdf = pd.DataFrame(team_data).sort_values("strength", ascending=False)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Team Statistics", fontsize=16, fontweight="bold", color=GOLD)
    fig.patch.set_facecolor(DARK)

    metrics = [
        ("strength",    "Overall Win Rate",          TEAL),
        ("recent_form", "Recent Form (last 5 avg)",  GREEN),
        ("batting",     "Avg Batting Score",          GOLD),
        ("bowling",     "Bowling Strength",           RED),
    ]

    for ax, (col, title, color) in zip(axes.flat, metrics):
        vals = tdf[col].values
        bars = ax.bar(range(len(tdf)), vals, color=color, edgecolor="none", alpha=0.85)
        ax.set_xticks(range(len(tdf)))
        ax.set_xticklabels(tdf["team"], fontsize=7)
        ax.set_title(title, color=GOLD, fontweight="bold")
        ax.yaxis.grid(True); ax.set_axisbelow(True)
        # Value labels
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{val:.2f}", ha="center", va="bottom", fontsize=7, color="white")

    fig.tight_layout()
    out = REPORTS_DIR / "2_team_stats.png"
    fig.savefig(out, bbox_inches="tight", dpi=150, facecolor=DARK)
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── 3. Venue analysis ─────────────────────────────────────────────────────────
def plot_venue_analysis():
    venue_rows = []
    for venue, stats in store.venue_stats.items():
        venue_rows.append({
            "venue": venue.split(" ")[0],
            "avg_score": stats["avg_score"],
            "chasing_adv": stats["chasing_adv"],
        })
    vdf = pd.DataFrame(venue_rows).sort_values("avg_score", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Venue Intelligence", fontsize=16, fontweight="bold", color=GOLD)
    fig.patch.set_facecolor(DARK)

    ax = axes[0]
    colors = [GOLD if v == vdf["avg_score"].max() else TEAL for v in vdf["avg_score"]]
    ax.barh(vdf["venue"][::-1], vdf["avg_score"][::-1], color=colors[::-1], edgecolor="none")
    ax.set_title("Avg First-Innings Score by Venue", color=GOLD, fontweight="bold")
    ax.set_xlabel("Avg Score")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    ax.axvline(vdf["avg_score"].mean(), color=RED, linestyle="--", linewidth=1.5, label="Mean")
    ax.legend()

    ax = axes[1]
    colors2 = [GREEN if v > 0.5 else RED for v in vdf["chasing_adv"]]
    ax.barh(vdf["venue"][::-1], vdf["chasing_adv"][::-1], color=colors2[::-1], edgecolor="none")
    ax.axvline(0.5, color="white", linestyle="--", linewidth=1.5, alpha=0.5)
    ax.set_title("Chasing Win % by Venue", color=GOLD, fontweight="bold")
    ax.set_xlabel("Fraction of Matches Won Chasing")
    ax.set_xlim(0, 1)
    ax.xaxis.grid(True); ax.set_axisbelow(True)

    fig.tight_layout()
    out = REPORTS_DIR / "3_venue_analysis.png"
    fig.savefig(out, bbox_inches="tight", dpi=150, facecolor=DARK)
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── 4. ROC curves ─────────────────────────────────────────────────────────────
def plot_roc_curves():
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(DARK)

    for model, name, color in [
        (lr_model,  "Logistic Regression", TEAL),
        (xgb_model, "XGBoost",             GOLD),
    ]:
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2.5, label=f"{name}  (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", linewidth=1.2, label="Random baseline")
    ax.fill_between(fpr, tpr, alpha=0.05, color=GOLD)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Model Comparison", color=GOLD, fontweight="bold", fontsize=13)
    ax.legend(loc="lower right", framealpha=0.2)
    ax.yaxis.grid(True); ax.xaxis.grid(True); ax.set_axisbelow(True)

    fig.tight_layout()
    out = REPORTS_DIR / "4_roc_curves.png"
    fig.savefig(out, bbox_inches="tight", dpi=150, facecolor=DARK)
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── 5. Feature importance ─────────────────────────────────────────────────────
def plot_feature_importance():
    fi = get_feature_importance(
        model_path=str(ROOT / "models" / "xgboost.pkl"),
        feature_columns_path=str(ROOT / "models" / "feature_columns.json"),
    )
    top = fi.head(15)

    fig, ax = plt.subplots(figsize=(9, 7))
    fig.patch.set_facecolor(DARK)

    colors = [GOLD if i == 0 else (TEAL if i < 5 else GREEN) for i in range(len(top))]
    bars = ax.barh(top["feature"][::-1], top["importance"][::-1],
                   color=colors[::-1], edgecolor="none")
    ax.set_title("XGBoost Feature Importance (top 15)", color=GOLD, fontweight="bold", fontsize=13)
    ax.set_xlabel("Importance Score")
    ax.xaxis.grid(True); ax.set_axisbelow(True)

    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.0005, bar.get_y() + bar.get_height()/2,
                f"{w:.4f}", va="center", fontsize=8, color=GREY)

    fig.tight_layout()
    out = REPORTS_DIR / "5_feature_importance.png"
    fig.savefig(out, bbox_inches="tight", dpi=150, facecolor=DARK)
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── 6. Confusion matrices ─────────────────────────────────────────────────────
def plot_confusion_matrices():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Confusion Matrices", fontsize=15, fontweight="bold", color=GOLD)
    fig.patch.set_facecolor(DARK)

    for ax, model, name in [
        (axes[0], lr_model,  "Logistic Regression"),
        (axes[1], xgb_model, "XGBoost"),
    ]:
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(cm, display_labels=["Team2 Wins", "Team1 Wins"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, color=GOLD, fontweight="bold")
        ax.set_facecolor(MID)
        for text in ax.texts:
            text.set_color("white")

    fig.tight_layout()
    out = REPORTS_DIR / "6_confusion_matrices.png"
    fig.savefig(out, bbox_inches="tight", dpi=150, facecolor=DARK)
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── 7. Calibration curves ─────────────────────────────────────────────────────
def plot_calibration():
    from sklearn.calibration import calibration_curve

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor(DARK)

    for model, name, color in [
        (lr_model,  "Logistic Regression", TEAL),
        (xgb_model, "XGBoost",             GOLD),
    ]:
        proba = model.predict_proba(X_test)[:, 1]
        frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=8)
        ax.plot(mean_pred, frac_pos, "o-", color=color, linewidth=2, label=name)

    ax.plot([0, 1], [0, 1], "--", color=GREY, linewidth=1.5, label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Calibration Curves", color=GOLD, fontweight="bold", fontsize=13)
    ax.legend(framealpha=0.2)
    ax.yaxis.grid(True); ax.xaxis.grid(True); ax.set_axisbelow(True)

    fig.tight_layout()
    out = REPORTS_DIR / "7_calibration.png"
    fig.savefig(out, bbox_inches="tight", dpi=150, facecolor=DARK)
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── 8. Probability distribution ───────────────────────────────────────────────
def plot_prob_distribution():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Predicted Probability Distributions", fontsize=14, fontweight="bold", color=GOLD)
    fig.patch.set_facecolor(DARK)

    for ax, model, name in [
        (axes[0], lr_model,  "Logistic Regression"),
        (axes[1], xgb_model, "XGBoost"),
    ]:
        proba = model.predict_proba(X_test)[:, 1]
        pos_proba = proba[y_test == 1]
        neg_proba = proba[y_test == 0]

        ax.hist(pos_proba, bins=20, alpha=0.65, color=GREEN, label="Team1 Wins (actual)", edgecolor="none")
        ax.hist(neg_proba, bins=20, alpha=0.65, color=RED,   label="Team2 Wins (actual)", edgecolor="none")
        ax.axvline(0.5, color="white", linestyle="--", linewidth=1.5, alpha=0.7)
        ax.set_title(name, color=GOLD, fontweight="bold")
        ax.set_xlabel("Predicted P(Team1 wins)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8, framealpha=0.2)
        ax.yaxis.grid(True); ax.set_axisbelow(True)

    fig.tight_layout()
    out = REPORTS_DIR / "8_prob_distribution.png"
    fig.savefig(out, bbox_inches="tight", dpi=150, facecolor=DARK)
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ── Console summary ───────────────────────────────────────────────────────────
def print_console_summary():
    print("\n" + "=" * 62)
    print("  MODEL EVALUATION SUMMARY")
    print("=" * 62)
    print(f"  {'Model':<26} {'Accuracy':>9} {'ROC AUC':>9} {'Log Loss':>9}")
    print("  " + "-" * 58)
    for m in summary["models"]:
        marker = " 🏆" if m["model"] == summary["best_model"] else "   "
        print(f"  {m['model']:<26} {m['accuracy']:>9.4f} {m['roc_auc']:>9.4f} {m['log_loss']:>9.4f}{marker}")
    print()
    print(f"  XGBoost 5-fold CV AUC : {summary['cv_auc_mean']:.4f} ± {summary['cv_auc_std']:.4f}")
    print(f"  Best model            : {summary['best_model']}")
    print(f"  Feature count         : {len(summary['feature_columns'])}")
    print(f"  Train samples         : {len(X_train)}")
    print(f"  Test samples          : {len(X_test)}")
    print("=" * 62)

    print("\n  Top 10 Features (XGBoost):")
    fi = get_feature_importance(
        model_path=str(ROOT / "models" / "xgboost.pkl"),
        feature_columns_path=str(ROOT / "models" / "feature_columns.json"),
    )
    for i, row in fi.head(10).iterrows():
        bar = "█" * int(row["importance"] * 500)
        print(f"  {i+1:>2}. {row['feature']:<35} {bar:<20} {row['importance']:.4f}")
    print()


# ── Run all ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n  Generating evaluation report → {REPORTS_DIR}/\n")
    plot_dataset_overview()
    plot_team_stats()
    plot_venue_analysis()
    plot_roc_curves()
    plot_feature_importance()
    plot_confusion_matrices()
    plot_calibration()
    plot_prob_distribution()
    print_console_summary()
    print(f"  All charts saved to {REPORTS_DIR}/\n")
