"""
src/evaluation/metrics.py
--------------------------
Unified evaluation utilities for credit risk models.

Computes ROC-AUC, PR-AUC, Brier score, classification report,
and threshold-sensitivity analysis consistent with Chapter 4 of
the dissertation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import THRESHOLDS


@dataclass
class ModelMetrics:
    """Container for a single model's evaluation results."""
    model_name:   str
    roc_auc:      float
    pr_auc:       float
    brier_score:  float
    threshold_df: Optional[object] = None   # pd.DataFrame
    report:       Optional[str]    = None

    def summary(self) -> str:
        return (
            f"{'─'*40}\n"
            f"  Model       : {self.model_name}\n"
            f"  ROC-AUC     : {self.roc_auc:.4f}\n"
            f"  PR-AUC      : {self.pr_auc:.4f}\n"
            f"  Brier Score : {self.brier_score:.4f}\n"
            f"{'─'*40}"
        )


def evaluate(
    y_true:     np.ndarray,
    y_proba:    np.ndarray,
    model_name: str = "Model",
    threshold:  float = 0.5,
) -> ModelMetrics:
    """
    Compute the full suite of evaluation metrics.

    Parameters
    ----------
    y_true     : ground-truth binary labels
    y_proba    : predicted default probabilities
    model_name : label for reporting
    threshold  : decision threshold for classification report

    Returns
    -------
    ModelMetrics dataclass
    """
    import pandas as pd

    roc   = roc_auc_score(y_true, y_proba)
    pr    = average_precision_score(y_true, y_proba)
    brier = brier_score_loss(y_true, y_proba)

    y_pred = (y_proba >= threshold).astype(int)
    report = classification_report(
        y_true, y_pred,
        target_names=["Non-Default (0)", "Default (1)"],
    )

    # Threshold sensitivity analysis
    rows = []
    for t in THRESHOLDS:
        yp = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, yp).ravel()
        recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        f2 = fbeta_score(y_true, yp, beta=2, zero_division=0)
        rows.append({
            "Threshold": t,
            "Recall":    round(recall, 3),
            "Precision": round(precision, 3),
            "F2-Score":  round(f2, 3),
        })
    threshold_df = pd.DataFrame(rows)

    return ModelMetrics(
        model_name=model_name,
        roc_auc=round(roc, 4),
        pr_auc=round(pr, 4),
        brier_score=round(brier, 4),
        threshold_df=threshold_df,
        report=report,
    )


def compare_models(metrics_list: List[ModelMetrics]) -> None:
    """
    Print a side-by-side comparison table (mirrors Table 4.4
    in the dissertation).
    """
    header = f"{'Model':<25} {'ROC-AUC':>10} {'PR-AUC':>10} {'Brier':>10}"
    print("\n" + "═" * len(header))
    print(header)
    print("─" * len(header))
    for m in metrics_list:
        print(f"{m.model_name:<25} {m.roc_auc:>10.4f} {m.pr_auc:>10.4f} {m.brier_score:>10.4f}")
    print("═" * len(header) + "\n")


def graph_homophily_report(diagnostics: dict) -> None:
    """
    Pretty-print KNN graph quality diagnostics (mirrors Table 3.1).
    """
    print("\n── KNN Graph Diagnostics ──────────────────")
    print(f"  Label homophily ratio : {diagnostics['homophily_ratio']}")
    print(f"  Random chance         : {diagnostics['random_homophily']}")
    print(f"  Homophily lift        : {diagnostics['homophily_lift']}")
    if diagnostics["homophily_lift"] < 1.05:
        print("  ⚠  Lift ≈ 1 — graph provides no useful label signal.")
    print("─" * 44 + "\n")
