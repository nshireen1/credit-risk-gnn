"""
src/visualization/plots.py
---------------------------
Reproducible plots for all figures in the dissertation results.

All functions save to outputs/ and return the matplotlib Figure object
so they can be embedded in notebooks or the Streamlit app (Phase 2).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

from src.config import OUTPUT_DIR

plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi":      150,
})

PALETTE = {
    "primary":   "#2563EB",   # blue
    "secondary": "#16A34A",   # green
    "danger":    "#DC2626",   # red
    "neutral":   "#6B7280",   # gray
    "random":    "#9CA3AF",   # light gray (baselines)
}


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "Model",
    save: bool = True,
) -> plt.Figure:
    """ROC curve with AUC annotation (Figure 4.1 equivalent)."""
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(
        y_true, y_proba,
        name=f"{model_name} (AUC = {auc:.3f})",
        color=PALETTE["primary"], ax=ax,
    )
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["random"], label="Random chance")
    ax.set_title(f"ROC Curve — {model_name}")
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / f"roc_{model_name.lower().replace(' ', '_')}.png")
    return fig


def plot_pr_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "Model",
    save: bool = True,
) -> plt.Figure:
    """Precision-Recall curve (Figure 4.2 equivalent)."""
    baseline = y_true.mean()
    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(
        y_true, y_proba,
        name=model_name,
        color=PALETTE["primary"], ax=ax,
    )
    ax.axhline(baseline, linestyle="--", color=PALETTE["random"],
               label=f"No-skill baseline ({baseline:.2f})")
    ax.set_title(f"Precision-Recall Curve — {model_name}")
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / f"pr_{model_name.lower().replace(' ', '_')}.png")
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
    model_name: str = "Model",
    save: bool = True,
) -> plt.Figure:
    """Confusion matrix (Figure 4.3 equivalent)."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Non-Default", "Default"]).plot(
        ax=ax, colorbar=False,
        cmap="Blues",
    )
    ax.set_title(f"Confusion Matrix — {model_name} (threshold={threshold})")
    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / f"cm_{model_name.lower().replace(' ', '_')}.png")
    return fig


def plot_feature_importance(
    model,
    feature_names: List[str],
    top_n: int = 15,
    save: bool = True,
) -> plt.Figure:
    """Horizontal bar chart of XGBoost feature importances (Figure 4.4)."""
    importance = model.feature_importances_
    idx = np.argsort(importance)[-top_n:]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(
        np.array(feature_names)[idx],
        importance[idx],
        color=PALETTE["primary"],
        height=0.6,
    )
    ax.set_xlabel("Importance score")
    ax.set_title(f"Top {top_n} Feature Importances (XGBoost)")
    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / "feature_importance.png")
    return fig


def plot_gnn_training_history(
    history: List[dict],
    save: bool = True,
) -> plt.Figure:
    """
    Dual-panel training history for GNN (Figure 4.5 equivalent).
    Left: loss curve. Right: validation AUC vs random chance baseline.
    """
    epochs    = [h["epoch"]   for h in history]
    losses    = [h["loss"]    for h in history]
    val_aucs  = [h["val_auc"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, losses, color=PALETTE["danger"])
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")

    ax2.plot(epochs, val_aucs, color=PALETTE["primary"], label="Val AUC")
    ax2.axhline(0.5, linestyle="--", color=PALETTE["random"],
                label="Random chance (0.5)")
    ax2.set_title("Validation AUC")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("ROC-AUC")
    ax2.legend(fontsize=9)
    ax2.set_ylim(0.4, 0.65)

    fig.suptitle("Temporal GNN Training History", fontweight="bold")
    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / "gnn_training_history.png")
    return fig


def plot_class_distribution(
    y: np.ndarray,
    save: bool = True,
) -> plt.Figure:
    """Bar chart of default vs non-default counts (Figure 3.1)."""
    classes = ["Non-Default", "Default"]
    counts  = [(y == 0).sum(), (y == 1).sum()]
    pcts    = [c / len(y) * 100 for c in counts]

    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(classes, counts,
                  color=[PALETTE["primary"], PALETTE["danger"]],
                  width=0.5)
    for bar, pct in zip(bars, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 300,
            f"{pct:.1f}%",
            ha="center", va="bottom", fontsize=10,
        )
    ax.set_title("Class Distribution — Lending Club 2018")
    ax.set_ylabel("Count")
    plt.tight_layout()
    if save:
        fig.savefig(OUTPUT_DIR / "class_distribution.png")
    return fig
