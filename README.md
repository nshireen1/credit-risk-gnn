# Credit Risk Modelling: When Graph Neural Networks Fail (and Why)

> **TL;DR** — I built a temporal GNN to model P2P loan default risk using Lending Club data. It achieved AUC = 0.500 — random chance. This repo documents exactly why it failed, what theory predicted the failure in advance, and what a semantically grounded fix looks like.

---

## The Research Question

Peer-to-peer lending platforms like Lending Club operate on a critical assumption: borrower default risk can be assessed from individual features alone. But financial distress is rarely isolated — it propagates through shared economic shocks, geographic clusters, and systemic contagion.

**Can Graph Neural Networks capture inter-borrower dependency risk that XGBoost misses?**

The answer, it turns out, depends entirely on one question nobody was asking: *does the graph actually mean anything?*

---

## Results

| Model | ROC-AUC | PR-AUC | Brier Score |
|-------|---------|--------|-------------|
| **XGBoost (baseline)** | **0.695** | **0.306** | **0.142** |
| Temporal GNN (KNN graph) | 0.500 | 0.166 | 0.151 |

The GNN performs no better than random chance. This is not a bug — it is the **expected outcome** of applying message-passing to a semantically invalid graph.

---

## Why the GNN Failed: A Post-Mortem

### 1. The graph construction fallacy
The KNN graph connects borrowers based on feature similarity. This assumes:

> *"Two borrowers with similar DTI ratios and loan grades are connected in a risk-relevant way."*

This assumption has no grounding in economics. **Similarity is not contagion.** Credit risk propagates through causal mechanisms (shared employer, geographic proximity, supply chain links) — not feature proximity in a high-dimensional space.

**Pre-modelling diagnostic evidence:**

| Metric | Value |
|--------|-------|
| Label homophily ratio | 0.191 |
| Random chance homophily | 0.187 |
| Homophily lift | ~1.02 |

A lift of 1.02 means connected nodes share the same default label *almost exactly as often as random pairs*. The graph provides no useful predictive structure. The GNN's failure was theoretically predictable before training began.

### 2. Architectural mismatch
The model combines a GATv2 graph attention layer with a GRU recurrent cell. On a **static graph**, the GATv2 produces identical node embeddings at every time step. The GRU therefore processes:

```
[embedding_A, embedding_A, embedding_A, ...]
```

A constant sequence has **zero temporal entropy**. The recurrent component is functionally redundant — it cannot learn from a signal that never changes.

### 3. Ablation confirmation
Removing the GRU (pure GATv2) produced identical results (AUC ≈ 0.50), confirming the root cause is the invalid graph structure, not the architecture.

---

## XGBoost Deep Dive

The XGBoost model achieves AUC = 0.695, consistent with published benchmarks on the Lending Club dataset (0.68–0.71, Petropoulos et al., 2022).

**Top predictive features:** `grade_D`, `grade_C`, `term`, `int_rate` — confirming that Lending Club's own internal risk ratings encode most of the predictive signal. This finding has a practical implication: a production model should weight platform-generated features heavily.

**The class imbalance problem (18.7% default rate):**

| scale_pos_weight | Recall | Precision | F2-Score |
|-----------------|--------|-----------|----------|
| 1 (baseline) | 0.18 | 0.65 | 0.31 |
| 3 | 0.45 | 0.52 | 0.48 |
| 5 | 0.62 | 0.41 | 0.49 |

Default threshold (0.5) misses 82% of defaulters. Adjusting `scale_pos_weight` or the decision threshold is **required before production deployment**.

---

## What Should Have Been Built Instead

Chapter 6 of the original dissertation proposes three theoretically-grounded alternatives. **Alternative 2 is implemented in the `bipartite-gnn` branch (Phase 2):**

| Alternative | Graph construction | Economic rationale |
|-------------|-------------------|--------------------|
| Geographic graph | Borrowers in same ZIP prefix | Shared exposure to local economic shocks |
| **Bipartite graph** ← *next* | Borrower ↔ loan_purpose nodes | Learns risk embeddings per purpose category |
| Motif-based graph | Triangle subgraph patterns | Detects collusive fraud rings |

---

## Repository Structure

```
credit-risk-gnn/
├── main.py                      # Full pipeline entrypoint
├── requirements.txt
├── src/
│   ├── config.py                # All hyperparameters — change here only
│   ├── data/
│   │   └── preprocessing.py     # Load, clean, feature engineer, split
│   ├── models/
│   │   ├── xgboost_model.py     # Baseline model
│   │   └── temporal_gnn.py      # GNN (documented failure case)
│   ├── evaluation/
│   │   └── metrics.py           # ROC-AUC, PR-AUC, threshold analysis
│   └── visualization/
│       └── plots.py             # Reproducible figures
├── notebooks/
│   └── 01_exploratory_analysis.ipynb
├── outputs/                     # Generated plots (git-ignored)
└── data/                        # Raw CSV (git-ignored)
```

---

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/shireen-nandigam/credit-risk-gnn
cd credit-risk-gnn
pip install -r requirements.txt

# 2. Download the dataset
# https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv
# Place CSV in data/

# 3. Run the full pipeline
python main.py
```

**Expected output:**
```
XGBoost   ROC-AUC: 0.6948   PR-AUC: 0.3058   Brier: 0.1422
GNN       ROC-AUC: 0.4995   PR-AUC: 0.1655   Brier: 0.1506
```

---

## Key Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| xgboost | 2.0.3 | Gradient boosting baseline |
| torch-geometric | 2.5.0 | GNN implementation |
| scikit-learn | 1.4.1 | Preprocessing, metrics |
| shap | 0.45.0 | Explainability (Phase 2) |
| streamlit | 1.32.0 | Live demo app (Phase 2) |

---

## What's Next

- **[In progress]** `bipartite-gnn` branch — heterogeneous borrower ↔ purpose graph
- **[Planned]** SHAP explainability dashboard with Streamlit
- **[Planned]** Geographic graph using ZIP-code clustering

---

## Citation

Based on MSc dissertation:

> Nandigam, S. (2025). *A Comparative Analysis of Individual and Network-Based Credit Risk Models*. MSc Business Analytics, Warwick Business School.

Dataset: Lending Club Loan Data (Singh, 2018) via [Kaggle](https://www.kaggle.com/datasets/adarshsng/lending-club-loan-data-csv).

---

## Author

**Shireen Nandigam** — MSc Business Analytics, University of Warwick  
[LinkedIn](https://linkedin.com/in/shireen11) · [Email](mailto:nandigamshireen@gmail.com)
