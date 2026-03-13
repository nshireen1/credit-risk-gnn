"""
src/models/temporal_gnn.py
---------------------------
Temporal GNN feasibility study model (GATv2 + GRU).

⚠️  IMPORTANT — READ BEFORE USING
This model is intentionally included as a documented failure case.
The GNN achieves ROC-AUC ≈ 0.50 (random chance) because the KNN
graph constructed from feature similarity provides no meaningful
predictive signal.

Key findings from post-mortem analysis:
  1. KNN graph produces near-random label homophily (0.191 vs 0.187
     expected by chance) — "similarity is not contagion."
  2. GATv2+GRU architecture is mismatched to a static graph: the GRU
     processes a constant sequence [v, v, v, ...] with zero temporal
     entropy, making the recurrent component functionally redundant.

See Chapter 5 of the dissertation for the full diagnostic post-mortem.
See src/models/bipartite_gnn.py (coming in Phase 2) for the fix.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

from src.config import GNN_PARAMS, RANDOM_SEED

logger = logging.getLogger(__name__)

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ── Graph construction ─────────────────────────────────────────────────────

def build_knn_graph(
    X_scaled: np.ndarray,
    k: int = GNN_PARAMS["k_neighbors"],
) -> torch.Tensor:
    """
    Construct a K-Nearest Neighbors borrower similarity graph.

    Connects each borrower node to its k most feature-similar neighbours.
    This is the deliberately weak heuristic from the dissertation — it
    assumes "similarity implies shared risk" which is theoretically
    unsound.

    Parameters
    ----------
    X_scaled : np.ndarray, shape (n_nodes, n_features)
        StandardScaler-normalised feature matrix.
    k : int
        Number of neighbours per node.

    Returns
    -------
    edge_index : torch.Tensor, shape (2, n_edges)
    """
    logger.info("Building KNN graph (k=%d, n=%d)...", k, len(X_scaled))
    nbrs = NearestNeighbors(n_neighbors=k, algorithm="ball_tree").fit(X_scaled)
    _, indices = nbrs.kneighbors(X_scaled)
    source = np.repeat(np.arange(len(indices)), k)
    target = indices.flatten()
    edge_index = torch.tensor([source, target], dtype=torch.long)
    logger.info("Graph has %d edges.", edge_index.shape[1])
    return edge_index


def graph_diagnostics(
    edge_index: torch.Tensor,
    labels: np.ndarray,
) -> dict:
    """
    Compute pre-modelling graph quality diagnostics.

    Returns a dict with:
      - homophily_ratio: fraction of edges linking same-label nodes
      - random_homophily: expected homophily by chance (= proportion of
        majority class squared + minority squared)
      - homophily_lift: ratio / random_homophily

    A lift ≈ 1.0 indicates the graph provides no useful label signal.
    The dissertation observed lift ≈ 1.02 — essentially random.
    """
    src, dst = edge_index[0].numpy(), edge_index[1].numpy()
    same_label = (labels[src] == labels[dst]).mean()
    p_pos = labels.mean()
    random_chance = p_pos**2 + (1 - p_pos)**2
    return {
        "homophily_ratio":  round(float(same_label), 4),
        "random_homophily": round(float(random_chance), 4),
        "homophily_lift":   round(float(same_label / random_chance), 4),
    }


# ── Model architecture ─────────────────────────────────────────────────────

class TemporalGNN(nn.Module):
    """
    GATv2 + GRUCell recurrent graph network.

    Architecture
    ------------
    1. GATv2Conv  — graph attention layer aggregates neighbour features
    2. GRUCell    — recurrent layer processes the sequence of monthly
                    graph embeddings (see dissertation §3.4.4)
    3. Linear     — sigmoid output layer predicts default probability

    Known failure mode
    ------------------
    On a static graph (fixed edges and features), GATv2 produces
    identical embeddings every time step. The GRU cell therefore
    receives [v, v, v, ...] — a zero-entropy sequence — and cannot
    learn temporal patterns. Removing the GRU (ablation study in
    Table 3.2) does not improve performance, confirming the root
    cause is the semantically invalid graph, not the architecture.
    """

    def __init__(
        self,
        node_feature_dim: int,
        gnn_out_channels: int = GNN_PARAMS["gnn_out_channels"],
        gru_hidden:       int = GNN_PARAMS["gru_hidden"],
    ) -> None:
        super().__init__()
        self.gnn  = GATv2Conv(node_feature_dim, gnn_out_channels, heads=2, concat=False)
        self.gru  = nn.GRUCell(gnn_out_channels, gru_hidden)
        self.head = nn.Linear(gru_hidden, 1)

    def forward(
        self,
        x:          torch.Tensor,
        edge_index: torch.Tensor,
        h:          torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x          : node feature matrix (n_nodes, n_features)
        edge_index : graph connectivity (2, n_edges)
        h          : GRU hidden state   (n_nodes, gru_hidden)

        Returns
        -------
        logits : (n_nodes,) — raw scores (apply sigmoid for probabilities)
        h_new  : updated hidden state
        """
        z = F.relu(self.gnn(x, edge_index))
        h = self.gru(z, h)
        return self.head(h).squeeze(-1), h


# ── Training loop ──────────────────────────────────────────────────────────

def train_gnn(
    node_features:     torch.Tensor,
    edge_index:        torch.Tensor,
    labels:            torch.Tensor,
    train_ids:         np.ndarray,
    val_ids:           np.ndarray,
    test_ids:          np.ndarray,
    month_id_map:      dict,
    epochs:            int = GNN_PARAMS["epochs"],
    lr:                float = GNN_PARAMS["learning_rate"],
) -> Tuple[TemporalGNN, list]:
    """
    Train the TemporalGNN and return the model + validation AUC history.

    The training loop iterates over monthly batches to simulate the
    temporal structure — though on a static graph this is functionally
    equivalent to a single forward pass.

    Parameters
    ----------
    node_features : (n_nodes, n_features)
    edge_index    : (2, n_edges)
    labels        : (n_nodes,) float tensor
    train_ids     : node indices in training set
    val_ids       : node indices in validation set
    test_ids      : node indices in test set
    month_id_map  : {month_int: np.array of borrower_ids}
    epochs, lr    : training settings

    Returns
    -------
    model : trained TemporalGNN
    history : list of dicts with epoch-level metrics
    """
    from sklearn.metrics import roc_auc_score

    n_nodes   = node_features.shape[0]
    gru_h_dim = GNN_PARAMS["gru_hidden"]
    model     = TemporalGNN(node_features.shape[1])
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()
    history   = []

    for epoch in range(1, epochs + 1):
        model.train()
        h = torch.zeros(n_nodes, gru_h_dim)
        total_loss = 0.0

        for month, ids in month_id_map.items():
            if len(ids) == 0:
                continue
            optimiser.zero_grad()
            preds, h_new = model(node_features, edge_index, h)
            h = h_new.detach()
            loss = criterion(preds[ids], labels[ids])
            loss.backward()
            optimiser.step()
            total_loss += loss.item()

        model.eval()
        with torch.no_grad():
            preds_all, _ = model(node_features, edge_index, h.clone())
            probs = torch.sigmoid(preds_all).numpy()

        val_auc  = roc_auc_score(labels[val_ids].numpy(),  probs[val_ids])
        test_auc = roc_auc_score(labels[test_ids].numpy(), probs[test_ids])

        history.append({
            "epoch": epoch,
            "loss":  total_loss / max(len(month_id_map), 1),
            "val_auc":  val_auc,
            "test_auc": test_auc,
        })

        if epoch % 10 == 0:
            logger.info(
                "Epoch %3d | Loss %.4f | Val AUC %.4f | Test AUC %.4f",
                epoch, history[-1]["loss"], val_auc, test_auc,
            )

    return model, history
