# 07-GNN — Large-Scale Citation Node Classification (GCN vs. GAT)

End-to-end PyTorch Geometric (`PyG`) graph deep learning project benchmarking **Structure-Blind MLP Baseline → Graph Convolutional Network (GCN) → Over-Smoothing Depth Ablation → Multi-Head Graph Attention Network (GAT)** on **`ogbn-arxiv`**.

## Project Overview

- **Goal:** Classify Computer Science arXiv papers into 40 subject categories using both **128-dim text embeddings** and **citation-graph topology** under a realistic **temporal train/val/test split** (train on papers ≤2017, validate on 2018, test on 2019+).
- **Dataset:** **`ogbn-arxiv`** (`ogb.nodeproppred.PygNodePropPredDataset`) — **169,343 nodes, 1,166,243 directed edges** (converted to undirected for message passing), 128-dim features, 40 classes — the canonical modern successor to Cora.
- **Primary Metrics:** Official **OGB Evaluator Accuracy** (Val/Test) and **Macro F1**, plus **edge attention distribution inspection** for GAT.

## Key Concepts Covered

- **Transductive vs. inductive graph learning** and realistic temporal splitting
- **Message passing neural networks (MPNNs):** aggregate → update paradigm
- **GCN:** symmetric degree-normalized neighborhood aggregation `D⁻¹/² A D⁻¹/² X W`
- **Over-smoothing:** empirical depth comparison (`2 vs. 3 vs. 5` GCN layers) showing how excessive message passing washes out node individuality
- **GAT:** learned multi-head edge attention coefficients `α_ij` weighting informative citations over noisy ones
- **Scaling notes:** full-batch message passing vs. mini-batch `NeighborLoader` sampling for billion-edge graphs

### PyTorch Geometric ↔ Keras/TensorFlow Concept Map

| Concept | PyTorch Geometric | TensorFlow/Keras Equivalent |
| :--- | :--- | :--- |
| Graph container | `torch_geometric.data.Data(x, edge_index, y)` | Custom adjacency + feature tensors (e.g., Spektral/TF-GNN) |
| GCN layer | `GCNConv(in_c, out_c)` | Sparse matmul with normalized `A_hat` |
| GAT layer | `GATConv(in_c, out_c, heads=H)` | Multi-head sparse masked edge attention |
| Official split evaluation | `ogb.nodeproppred.Evaluator("ogbn-arxiv")` | `tf.keras.metrics.SparseCategoricalAccuracy` |

## Repository Layout

Strictly **notebook-only and self-contained**: `.gitignore`, `requirements.txt`, `README.md`, `walkthrough.ipynb`.

## Quickstart

```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```
In Google Colab, Step 2 auto-installs `torch_geometric` and `ogb`, handles PyTorch 2.6+ safe-loading compatibility for OGB checkpoints, and selects CUDA automatically.

## Expected Outputs (after running)

- `outputs/01_eda.png` — log-log node degree distribution, class imbalance across 40 arXiv CS areas & temporal split counts
- `outputs/02_eval.png` — validation accuracy curves, **MLP vs. GCN vs. GAT benchmark**, GCN over-smoothing depth curve & GAT attention-weight histogram
- `outputs/metrics.json` — official OGB Test/Val accuracy and Macro F1 for every model
- `models/best_gnn.pt` — checkpoint of the best-performing GNN
