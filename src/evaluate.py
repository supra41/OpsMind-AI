"""Metrics, operational (review-capacity) evaluation and evaluation plots."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, fbeta_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from src import config
from src import viz_style as vs
from src.viz_style import plt


def precision_recall_at_k(y, p, share: float) -> tuple[float, float]:
    """Precision and recall when only the top `share` highest-risk orders are reviewed."""
    y, p = np.asarray(y), np.asarray(p)
    k = max(1, int(round(share * len(p))))
    tie_break = np.random.default_rng(20_170_924).random(len(p))     # ties (e.g. constant scores) broken at random
    top = np.lexsort((tie_break, -p))[:k]
    tp = y[top].sum()
    return float(tp / k), float(tp / max(1, y.sum()))


def compute_metrics(y, p, threshold: float) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    p10, r10 = precision_recall_at_k(y, p, config.REVIEW_CAPACITY)
    return {
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "brier": brier_score_loss(y, p),
        "precision_at_10pct": p10,
        "recall_at_10pct": r10,
        "flagged_share": float(pred.mean()),
        "prevalence": float(y.mean()),
    }


def choose_thresholds(y_val, p_val) -> dict:
    """Thresholds chosen on VALIDATION data only.

    * capacity (primary): flag the top REVIEW_CAPACITY share of orders — the ops team's review budget;
    * medium: top MEDIUM_RISK_SHARE, used to label 'Medium' risk;
    * f2 (reference): maximises F2 (a missed delay assumed ~2x as costly as a wasted review).
    """
    cap = float(np.quantile(p_val, 1 - config.REVIEW_CAPACITY))
    med = float(np.quantile(p_val, 1 - config.MEDIUM_RISK_SHARE))
    grid = np.unique(np.quantile(p_val, np.linspace(0.5, 0.995, 200)))
    f2 = [fbeta_score(y_val, (p_val >= t).astype(int), beta=2, zero_division=0) for t in grid]
    return {"capacity": cap, "medium": med, "f2": float(grid[int(np.argmax(f2))]),
            "objective": f"review capacity = top {config.REVIEW_CAPACITY:.0%} of orders by predicted risk"}


def risk_category(p, thresholds: dict) -> np.ndarray:
    p = np.asarray(p)
    return np.where(p >= thresholds["capacity"], "High", np.where(p >= thresholds["medium"], "Medium", "Low"))


# --------------------------------------------------------------------------------------
# Plots (all on the same held-out period)
# --------------------------------------------------------------------------------------
def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / name)
    plt.close(fig)
    return f"figures/{name}"


MODEL_COLORS = [("Logistic", vs.SERIES[0]), ("Boost", vs.SERIES[1]), ("Forest", vs.SERIES[2]),
                ("Neural", vs.SERIES[6]), ("Dummy", vs.NEUTRAL)]


def model_color(name: str) -> str:
    """Colour follows the model (entity) in every chart, never its rank or plot order."""
    return next((c for key, c in MODEL_COLORS if key in name), vs.SERIES[3])


def _colors(names):
    return {n: model_color(n) for n in names}


def plot_roc(y, probs: dict, title_suffix="test"):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    col = _colors(probs)
    for n, p in probs.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=col[n], label=f"{n} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=vs.NEUTRAL, linewidth=1, linestyle="--")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curve — {title_suffix}")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, f"roc_{title_suffix}.png")


def plot_pr(y, probs: dict, title_suffix="test"):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    col = _colors(probs)
    for n, p in probs.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, color=col[n], label=f"{n} (AP {average_precision_score(y, p):.3f})")
    ax.axhline(np.mean(y), color=vs.NEUTRAL, linewidth=1, linestyle="--")
    ax.text(0.99, np.mean(y), f"prevalence {np.mean(y):.1%}", ha="right", va="bottom", fontsize=8, color=vs.TEXT_2)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1)
    ax.set_title(f"Precision–recall — {title_suffix}")
    ax.legend(fontsize=8, loc="upper right")
    return _save(fig, f"pr_{title_suffix}.png")


def plot_calibration(y, probs: dict, title_suffix="test"):
    fig, ax = plt.subplots(figsize=(5.4, 5))
    col = _colors(probs)
    hi = 0
    for n, p in probs.items():
        if np.ptp(p) == 0:
            continue
        frac, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        hi = max(hi, frac.max(), mean.max())
        ax.plot(mean, frac, marker="o", markersize=4, color=col[n], label=f"{n} (Brier {brier_score_loss(y, p):.4f})")
    ax.plot([0, hi], [0, hi], color=vs.NEUTRAL, linewidth=1, linestyle="--")
    ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed late rate")
    ax.set_title(f"Calibration (decile bins) — {title_suffix}")
    ax.legend(fontsize=8)
    return _save(fig, f"calibration_{title_suffix}.png")


def plot_confusion(y, p, threshold, name, title_suffix="test"):
    cm = confusion_matrix(y, (np.asarray(p) >= threshold).astype(int))
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ax.imshow(cm, cmap=vs.SEQ_BLUES)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n({cm[i, j] / cm.sum():.1%})", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else vs.TEXT)
    ax.set_xticks([0, 1], ["Pred on-time", "Pred late"]); ax.set_yticks([0, 1], ["On-time", "Late"])
    ax.set_title(f"{name} @ t={threshold:.3f} — {title_suffix}", fontsize=10)
    return _save(fig, f"confusion_{title_suffix}.png")


def plot_capacity(y, probs: dict, title_suffix="test"):
    shares = np.linspace(0.01, 0.5, 50)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    col = _colors(probs)
    for n, p in probs.items():
        pr = [precision_recall_at_k(y, p, s) for s in shares]
        ax[0].plot(100 * shares, [a for a, _ in pr], color=col[n], label=n)
        ax[1].plot(100 * shares, [b for _, b in pr], color=col[n], label=n)
    for a in ax:
        a.axvline(100 * config.REVIEW_CAPACITY, color=vs.NEUTRAL, linestyle="--", linewidth=1)
        a.set_xlabel("Share of orders reviewed (%)")
    ax[0].set_ylabel("Precision of review queue"); ax[1].set_ylabel("Share of all late orders caught")
    ax[0].set_title("Queue precision vs. capacity"); ax[1].set_title("Recall vs. capacity")
    ax[1].legend(fontsize=8, loc="lower right")
    return _save(fig, f"capacity_{title_suffix}.png")
