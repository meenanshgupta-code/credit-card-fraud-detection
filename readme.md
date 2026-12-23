# End-to-End Fraud & Financial Risk Analytics Suite

A three-stage machine learning and risk-engineering portfolio covering the full lifecycle of payment fraud defense—from single-transaction scoring and explainable analyst triage, to relational fraud-ring forensics, to zero-label anomaly detection and production drift governance.

## Architecture Overview

| Stage | Module | Core Problem Solved | Key Methods & Stack |
|---|---|---|---|
| **01** | [`01_tabular_fraud_detection/`](./01_tabular_fraud_detection) | Imbalanced point-transaction scoring & explainable analyst review | Logistic Regression vs. XGBoost, chronological `70/15/15` split, PR-AUC threshold tuning, SHAP reason codes, Streamlit dashboard |
| **02** | [`02_graph_fraud_ring_detection/`](./02_graph_fraud_ring_detection) | Coordinated fraud rings missed by row-level models | Strictly causal `NetworkX` motifs (bounded BFS cycles, 2-hop diamonds, pass-through symmetry, PageRank, Louvain), TreeSHAP, connected-component ring triage |
| **03** | [`03_anomaly_and_drift_monitoring/`](./03_anomaly_and_drift_monitoring) | Unseen zero-day attacks & silent production distribution drift | Zero-label Isolation Forest + PyTorch Autoencoder ensemble, PSI & KS-test drift governance, contamination-guarded retraining |

## Shared Engineering Standards
* **Zero Temporal Leakage:** Every module enforces chronological splitting and past-only feature engineering—no future transactions leak into training, scaling, or threshold selection.
* **Operational Realism:** Models are evaluated with imbalance-aware metrics (**PR-AUC**, precision/recall under alert budgets) and paired with downstream ops deliverables (SHAP reason codes, consolidated ring triage queues, and automated `OK / WATCH / RETRAIN` governance logs).
* **Reproducibility:** Built to run end-to-end inside Google Colab notebooks with exported visual diagnostics and CSV audit artifacts in each module folder.
