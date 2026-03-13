"""
src/data/preprocessing.py
--------------------------
Handles all data loading, cleaning, feature engineering, and
time-based train/val/test splitting for the Lending Club dataset.

All logic here mirrors the methodology in:
  Nandigam, S. (2025). A Comparative Analysis of Individual and
  Network-Based Credit Risk Models. MSc Dissertation, Warwick
  Business School.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DEFAULT_STATUSES,
    FEATURES,
    PAID_STATUS,
    RANDOM_SEED,
    STUDY_YEAR,
    TARGET_COL,
    TEST_MONTHS,
    TRAIN_MONTHS,
    VAL_MONTHS,
)

logger = logging.getLogger(__name__)


def load_raw_data(csv_path: Path) -> pd.DataFrame:
    """
    Load the Lending Club CSV, filter to STUDY_YEAR, and derive
    the binary default target variable.

    Parameters
    ----------
    csv_path : Path
        Path to the raw Lending Club CSV file.

    Returns
    -------
    pd.DataFrame
        Filtered dataframe with 'is_default' target column added.
    """
    logger.info("Loading raw data from %s", csv_path)

    cols = FEATURES + ["loan_status"]
    df = pd.read_csv(csv_path, usecols=cols, low_memory=False)

    # Parse issue date and filter to study year
    df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df = df[df["issue_d"].dt.year == STUDY_YEAR].copy()

    # Derive binary target
    final_statuses = [PAID_STATUS] + DEFAULT_STATUSES
    df = df[df["loan_status"].isin(final_statuses)]
    df[TARGET_COL] = df["loan_status"].apply(
        lambda x: 1 if x in DEFAULT_STATUSES else 0
    )
    df.drop(columns=["loan_status"], inplace=True)

    # Sort chronologically — critical for time-based split integrity
    df.sort_values("issue_d", inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["borrower_id"] = range(len(df))

    default_rate = df[TARGET_COL].mean() * 100
    logger.info(
        "Loaded %d loans (%.1f%% default rate)", len(df), default_rate
    )
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and encode features for modelling.

    Steps
    -----
    1. Parse 'term' (e.g. '36 months') → integer
    2. Parse 'emp_length' → float (years), impute median
    3. One-hot encode categorical columns
    4. Drop 'zip_code' (used only for graph construction later)

    Parameters
    ----------
    df : pd.DataFrame
        Output of load_raw_data().

    Returns
    -------
    pd.DataFrame
        Feature-engineered dataframe ready for modelling.
    """
    df = df.copy()

    # Parse term: ' 36 months' → 36
    df["term"] = df["term"].str.extract(r"(\d+)").astype(int)

    # Parse emp_length: '10+ years' → 10, '< 1 year' → 0
    df["emp_length"] = (
        df["emp_length"]
        .str.replace("< 1 year", "0 years", regex=False)
        .str.replace("10+ years", "10 years", regex=False)
        .str.extract(r"(\d+)")
        .astype(float)
    )
    df["emp_length"] = df["emp_length"].fillna(df["emp_length"].median())

    # Drop rows missing dti (small number, methodologically clean)
    df.dropna(subset=["dti"], inplace=True)

    # One-hot encode grade, home_ownership, purpose
    df = pd.get_dummies(
        df, columns=CATEGORICAL_FEATURES, drop_first=True, dtype=int
    )

    return df


def make_time_split(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split the dataset into train/val/test by loan issue month.

    This simulates real-world deployment: the model is trained on
    past loans and evaluated on future loans, preventing data leakage
    from future observations into the training signal.

    Train  : months 1–6  (Jan–Jun)
    Val    : months 7–9  (Jul–Sep)
    Test   : months 10–12 (Oct–Dec)

    Parameters
    ----------
    df : pd.DataFrame
        Output of engineer_features().

    Returns
    -------
    Tuple of (train_df, val_df, test_df)
    """
    df = df.copy()
    df["issue_month"] = df["issue_d"].dt.month

    train = df[df["issue_month"].isin(TRAIN_MONTHS)]
    val   = df[df["issue_month"].isin(VAL_MONTHS)]
    test  = df[df["issue_month"].isin(TEST_MONTHS)]

    logger.info(
        "Split sizes — train: %d, val: %d, test: %d",
        len(train), len(val), len(test),
    )
    return train, val, test


def get_feature_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract feature matrix X and label vector y from a split dataframe.

    Columns dropped: is_default, borrower_id, issue_d, issue_month.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,)
    """
    drop_cols = [TARGET_COL, "borrower_id", "issue_d", "issue_month"]
    drop_cols = [c for c in drop_cols if c in df.columns]

    X = df.drop(columns=drop_cols).values
    y = df[TARGET_COL].values
    return X, y


def scale_features(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Fit a StandardScaler on train, transform all splits.

    The scaler is fit on train data only to prevent leakage.

    Returns
    -------
    X_train_s, X_val_s, X_test_s : scaled arrays
    scaler : fitted StandardScaler (for inference use)
    """
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)
    return X_train_s, X_val_s, X_test_s, scaler
