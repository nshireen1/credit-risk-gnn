"""
config.py
---------
Central configuration for all model hyperparameters, data paths,
and experiment settings. Change values here — nowhere else.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).resolve().parent.parent
DATA_DIR   = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "outputs"

# Lending Club raw CSV — update this to your local path or keep default
RAW_DATA_PATH = DATA_DIR / "accepted_2007_to_2018Q4.csv"

# ── Data settings ─────────────────────────────────────────────────────────
STUDY_YEAR = 2018
DEFAULT_STATUSES = ["Charged Off", "Default", "Late (31-120 days)"]
PAID_STATUS      = "Fully Paid"

FEATURES = [
    "loan_amnt", "term", "int_rate", "grade",
    "dti", "annual_inc", "home_ownership",
    "purpose", "zip_code", "emp_length",
]
CATEGORICAL_FEATURES = ["grade", "home_ownership", "purpose"]
TARGET_COL = "is_default"

# Time-based train/val/test split (months 1–12 of STUDY_YEAR)
TRAIN_MONTHS = list(range(1, 7))    # Jan–Jun
VAL_MONTHS   = list(range(7, 10))   # Jul–Sep
TEST_MONTHS  = list(range(10, 13))  # Oct–Dec

RANDOM_SEED = 42

# ── XGBoost hyperparameters ───────────────────────────────────────────────
XGBOOST_PARAMS = {
    "objective":         "binary:logistic",
    "eval_metric":       "auc",
    "n_estimators":      200,
    "max_depth":         5,
    "learning_rate":     0.1,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "seed":              RANDOM_SEED,
}

# scale_pos_weight variants for cost-sensitive analysis
COST_SENSITIVE_WEIGHTS = [1, 3, 5]

# Classification thresholds for threshold-moving analysis
THRESHOLDS = [0.28, 0.35, 0.50]

# ── GNN hyperparameters ───────────────────────────────────────────────────
GNN_PARAMS = {
    "k_neighbors":       10,
    "gnn_out_channels":  64,
    "gru_hidden":        64,
    "learning_rate":     0.01,
    "epochs":            50,
}
