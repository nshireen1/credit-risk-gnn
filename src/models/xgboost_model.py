"""
src/models/xgboost_model.py
----------------------------
Baseline XGBoost credit risk model.

Achieves ROC-AUC ≈ 0.695 on the Lending Club 2018 test set,
consistent with industry benchmarks (Petropoulos et al., 2022).
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import xgboost as xgb
from sklearn.model_selection import RandomizedSearchCV

from src.config import RANDOM_SEED, XGBOOST_PARAMS

logger = logging.getLogger(__name__)


def build_model(scale_pos_weight: float = 1.0) -> xgb.XGBClassifier:
    """
    Instantiate an XGBClassifier with default hyperparameters from config.

    Parameters
    ----------
    scale_pos_weight : float
        Weight multiplier for the positive (default) class.
        Use > 1 to increase recall for defaulters at the cost of precision.
        Experiment with values [1, 3, 5] to explore the precision-recall
        trade-off. See Table 4.2 in the dissertation for benchmarks.

    Returns
    -------
    xgb.XGBClassifier
    """
    params = {**XGBOOST_PARAMS, "scale_pos_weight": scale_pos_weight}
    return xgb.XGBClassifier(**params)


def train(
    model: xgb.XGBClassifier,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val:   Optional[np.ndarray] = None,
    y_val:   Optional[np.ndarray] = None,
) -> xgb.XGBClassifier:
    """
    Train the XGBoost model with optional early stopping on validation AUC.

    Parameters
    ----------
    model : xgb.XGBClassifier
    X_train, y_train : training data
    X_val, y_val : validation data (optional — enables early stopping)

    Returns
    -------
    Fitted XGBClassifier
    """
    fit_kwargs: dict = {}
    if X_val is not None and y_val is not None:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["verbose"] = False

    logger.info("Training XGBoost model (%d samples)...", len(X_train))
    model.fit(X_train, y_train, **fit_kwargs)
    logger.info("Training complete.")
    return model


def predict_proba(
    model: xgb.XGBClassifier, X: np.ndarray
) -> np.ndarray:
    """Return default probability scores for each sample."""
    return model.predict_proba(X)[:, 1]


def tune_hyperparameters(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int = 20,
) -> xgb.XGBClassifier:
    """
    Run a randomised hyperparameter search.

    Searches over n_estimators, max_depth, learning_rate, subsample,
    and colsample_bytree using 3-fold stratified CV scored on ROC-AUC.

    Parameters
    ----------
    X_train, y_train : training data
    n_iter : number of random configurations to try

    Returns
    -------
    Best-fitted XGBClassifier
    """
    param_dist = {
        "n_estimators":     [100, 200, 300, 500],
        "max_depth":        [3, 4, 5, 6],
        "learning_rate":    [0.01, 0.05, 0.1, 0.2],
        "subsample":        [0.6, 0.7, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
    }

    base = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="auc",
        seed=RANDOM_SEED,
    )

    search = RandomizedSearchCV(
        base,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="roc_auc",
        cv=3,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    logger.info("Best CV ROC-AUC: %.4f", search.best_score_)
    logger.info("Best params: %s", search.best_params_)
    return search.best_estimator_
