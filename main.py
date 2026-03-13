"""
main.py
-------
Orchestrates the full experimental pipeline:

  1. Load and preprocess Lending Club 2018 data
  2. Train and evaluate XGBoost baseline
  3. Build KNN graph, run diagnostics
  4. Train and evaluate Temporal GNN
  5. Print comparative results table
  6. Save all plots to outputs/

Run from the repo root:
    python main.py

Results should reproduce:
    XGBoost ROC-AUC  ≈ 0.695
    GNN     ROC-AUC  ≈ 0.500 (random chance — intentional)
"""

import logging
import sys
from pathlib import Path

import numpy as np
import torch

from src.config import GNN_PARAMS, OUTPUT_DIR, RAW_DATA_PATH, RANDOM_SEED
from src.data.preprocessing import (
    engineer_features,
    get_feature_matrix,
    load_raw_data,
    make_time_split,
    scale_features,
)
from src.evaluation.metrics import (
    compare_models,
    evaluate,
    graph_homophily_report,
)
from src.models.temporal_gnn import (
    build_knn_graph,
    graph_diagnostics,
    train_gnn,
)
from src.models.xgboost_model import build_model, predict_proba, train
from src.visualization.plots import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_gnn_training_history,
    plot_pr_curve,
    plot_roc_curve,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. Data ──────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("  STEP 1: Data loading and preprocessing")
    logger.info("=" * 55)

    if not RAW_DATA_PATH.exists():
        logger.error(
            "Dataset not found at %s\n"
            "Download the Lending Club dataset from Kaggle:\n"
            "  https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv\n"
            "and place the CSV in the data/ directory.",
            RAW_DATA_PATH,
        )
        sys.exit(1)

    df_raw  = load_raw_data(RAW_DATA_PATH)
    df      = engineer_features(df_raw)
    train_df, val_df, test_df = make_time_split(df)

    X_train, y_train = get_feature_matrix(train_df)
    X_val,   y_val   = get_feature_matrix(val_df)
    X_test,  y_test  = get_feature_matrix(test_df)

    X_train_s, X_val_s, X_test_s, scaler = scale_features(
        X_train, X_val, X_test
    )

    feature_names = [
        c for c in df.columns
        if c not in ["is_default", "borrower_id", "issue_d", "issue_month"]
    ]

    plot_class_distribution(df["is_default"].values)

    # ── 2. XGBoost ────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("  STEP 2: XGBoost baseline")
    logger.info("=" * 55)

    xgb_model = build_model()
    xgb_model = train(xgb_model, X_train, y_train, X_val, y_val)
    xgb_proba = predict_proba(xgb_model, X_test)
    xgb_metrics = evaluate(y_test, xgb_proba, model_name="XGBoost")

    print(xgb_metrics.summary())
    print("\nClassification Report:\n", xgb_metrics.report)
    print("\nThreshold Sensitivity:\n", xgb_metrics.threshold_df.to_string(index=False))

    plot_roc_curve(y_test, xgb_proba, "XGBoost")
    plot_pr_curve(y_test, xgb_proba, "XGBoost")
    plot_confusion_matrix(y_test, xgb_proba, model_name="XGBoost")
    plot_feature_importance(xgb_model, feature_names)

    # ── 3. GNN ────────────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("  STEP 3: Temporal GNN (expected to fail at ≈ 0.50 AUC)")
    logger.info("=" * 55)

    # Build full-dataset feature matrix for GNN (transductive setting)
    drop_cols = ["is_default", "borrower_id", "issue_d", "issue_month"]
    drop_cols = [c for c in drop_cols if c in df.columns]
    df_feat   = df.drop(columns=drop_cols)

    from sklearn.preprocessing import StandardScaler as _SS
    X_all_scaled = _SS().fit_transform(df_feat.values)

    edge_index = build_knn_graph(X_all_scaled)
    diag = graph_diagnostics(edge_index, df["is_default"].values)
    graph_homophily_report(diag)

    node_features  = torch.from_numpy(df_feat.values).float()
    labels_tensor  = torch.from_numpy(df["is_default"].values).float()

    # Build month → borrower_id map for training loop
    df["issue_month"] = df["issue_d"].dt.month
    train_ids = df[df["issue_month"].isin(range(1, 7))]["borrower_id"].values
    val_ids   = df[df["issue_month"].isin(range(7, 10))]["borrower_id"].values
    test_ids  = df[df["issue_month"].isin(range(10, 13))]["borrower_id"].values

    month_id_map = {
        m: df[df["issue_month"] == m]["borrower_id"].values
        for m in range(1, 7)
    }

    _, history = train_gnn(
        node_features, edge_index, labels_tensor,
        train_ids, val_ids, test_ids, month_id_map,
    )

    plot_gnn_training_history(history)

    # Final GNN test metrics
    from src.models.temporal_gnn import TemporalGNN
    gnn_model = TemporalGNN(node_features.shape[1])
    gnn_model.eval()
    with torch.no_grad():
        h = torch.zeros(len(df), GNN_PARAMS["gru_hidden"])
        logits, _ = gnn_model(node_features, edge_index, h)
        gnn_proba = torch.sigmoid(logits).numpy()

    gnn_metrics = evaluate(
        df["is_default"].values[test_ids],
        gnn_proba[test_ids],
        model_name="Temporal GNN",
    )
    print(gnn_metrics.summary())

    # ── 4. Comparison ─────────────────────────────────────────────────────
    logger.info("=" * 55)
    logger.info("  STEP 4: Model comparison")
    logger.info("=" * 55)

    compare_models([xgb_metrics, gnn_metrics])

    logger.info("All plots saved to %s", OUTPUT_DIR)
    logger.info("Done.")


if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    main()
