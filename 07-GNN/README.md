# 07 — Graph Neural Networks: Citation Classification on `ogbn-arxiv` (GCN vs. GAT)

An end-to-end PyTorch Geometric (`PyG`) study quantifying the predictive value of **graph topology and learned edge attention** by benchmarking a **Structure-Blind Feature MLP → Multi-Layer GCN (+ over-smoothing depth ablation) → Multi-Head GAT** on the **`ogbn-arxiv`** citation network.
Evaluated on **169,343 CS arXiv papers and 1,166,243 directed citations** across 40 subject classes under the official **temporal split** (train ≤2017, val = 2018, test ≥2019), replacing toy Cora benchmarks with modern scale.
**Headline Result:** **68.92% OGB Test Accuracy | 0.4334 Macro F1** (`gcn_3layer`, `15,272` params) and **68.65% Test Acc | 0.4588 Macro F1** (`gat_4head`, `11,192` params) — **+18.0 accuracy pts and +25.0 Macro F1 pts** over the structure-blind MLP baseline (`50.94% / 0.2086`).

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Name & Source** | `ogbn-arxiv` — Open Graph Benchmark via PyG (`ogb.nodeproppred.PygNodePropPredDataset`) |
| **Scale & Modality** | **169,343 nodes** (papers), **1,166,243 directed edges** (citations, symmetrized to undirected for message passing), **128-dim word2vec** title/abstract node embeddings |
| **Target & Split** | 40 Computer Science arXiv subject categories; official **temporal split** (`train ≤2017`, `val = 2018`, `test ≥2019`) preventing future leakage |
| **Key Challenges** | Heavy-tailed degree distribution (citation hubs vs. isolated papers), severe class imbalance across 40 subfields, transductive message passing at ~170k-node scale, and **over-smoothing** as GCN depth grows |

## 2. Theoretical Foundations

### 2.0 Overview

Standard neural networks assume Euclidean grids (images) or ordered lines (text) with i.i.d. samples. **Graphs** $G = (V, E)$ represent irregular, non-Euclidean relationships where entities depend on their neighbors. Graph Neural Networks follow the **Message Passing Neural Network (MPNN)** paradigm—each node iteratively aggregates transformed neighbor features and updates its representation:

$$h_i^{(l+1)} = \mathrm{UPDATE}\!\left(h_i^{(l)}, \; \mathrm{AGGREGATE}_{j \in \mathcal{N}(i)}\!\left(\mathrm{MESSAGE}(h_i^{(l)}, h_j^{(l)}, e_{ij})\right)\right)$$

Because aggregation is symmetric (sum, mean, max, or softmax-weighted), MPNN layers are **permutation-equivariant** with respect to arbitrary node numbering.

### 2.1 Graph Convolutional Network (GCN)

- **How it works:** Motivated by a first-order localized spectral approximation (ChebNet), GCN adds self-loops ($\tilde{A} = A + I$) and applies **symmetric degree normalization**:

  $$H^{(l+1)} = \sigma\!\left(\tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2} H^{(l)} W^{(l)}\right)$$

  For each edge $(i, j)$, neighbor $j$'s message is weighted strictly by the fixed structural coefficient $\frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}}$, preventing high-degree hubs from exploding feature norms.
- **Advantages:** Simple, fast sparse matrix multiplication; strong baseline on **homophilic** graphs (where connected nodes tend to share labels, like citation networks).
- **Disadvantages:** Fixed isotropic weights cannot distinguish informative vs. noisy citations; full-batch propagation couples all nodes; susceptible to **over-smoothing** past 3–4 layers.
- **When to use:** Clean homophilic citation, co-purchase, or knowledge subgraphs requiring fast, strong neighborhood smoothing.

### 2.2 Graph Attention Network (GAT)

- **How it works:** GAT replaces GCN's static degree weights with **dynamic learned edge attention** computed from node features:

  $$e_{ij} = \mathrm{LeakyReLU}\!\left(a^\top [W h_i \,\|\, W h_j]\right), \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i)} \exp(e_{ik})}$$

  $$h_i^{(l+1)} = \sigma\!\left(\sum_{j \in \mathcal{N}(i)} \alpha_{ij} W h_j\right)$$

  Using **$K$ parallel attention heads** (concatenated in hidden layers, averaged in the output layer) stabilizes learning and captures multiple semantic citation relationships simultaneously.
- **Advantages:** Anisotropically focuses on relevant neighbors while down-weighting noisy cross-topic citations; works cleanly in inductive settings; exposes interpretable edge coefficients $\alpha_{ij}$.
- **Disadvantages:** Higher memory and compute cost per edge ($O(|E| \cdot K \cdot d)$) than GCN; sensitive to attention dropout and learning rate tuning.
- **When to use:** Graphs where neighbor importance varies sharply across edges, noisy citation/social links, or when edge-level explainability adds value.

### 2.3 Over-Smoothing, Transductive vs. Inductive Learning & Scaling

- **Over-Smoothing:** After $k$ message-passing layers, a node mixes information across its entire $k$-hop neighborhood. On connected graphs, stacking too many layers collapses every node embedding toward the same stationary subspace, erasing class boundaries and hurting accuracy. **Fixes:** shallow depths (`2–3`), **residual / initial-residual skip connections**, **Jumping Knowledge (JK-Net)** concatenation, `DropEdge`, and `PairNorm`.
- **Transductive vs. Inductive:** Full-batch `ogbn-arxiv` runs *transductively* (unlabeled validation/test node features and edges participate during propagation, while only training labels enter the loss). **Inductive** tasks (unseen molecules or new users) require neighborhood sampling frameworks like **GraphSAGE** or **Mini-Batch `NeighborLoader`**.
- **Scaling to Massive Graphs:** When graphs exceed GPU VRAM (e.g., `ogbn-products`, `ogbn-papers100M`), training samples fixed-size $k$-hop subgraphs (`NeighborLoader`), partitions graphs (`ClusterGCN`), or uses random-walk sampling (`GraphSAINT`).

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["ogbn-arxiv (169k nodes, 1.16M edges)"] --> B["EDA: Degree, Classes, Temporal Split"]
    B --> C["Symmetrize Edges (to_undirected)"]
    C --> D["GPU Graph Placement (data.x, edge_index)"]
    D --> E["Baseline: Feature-Only MLP"]
    D --> F["GCN (3-Layer + BN + Dropout)"]
    D --> G["GCN Over-Smoothing (Depth 2, 3, 5)"]
    D --> H["GAT (4-Head + Attn Inspection)"]
    E --> I["OGB Evaluator, Macro F1 & Export"]
    F --> I
    G --> I
    H --> I
```

## 4. Inputs & Outputs

| Submodel | Input | Architecture / Key Layers | Output Shape | Loss & Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline MLP** | `x: (169343, 128)` *(no edges)* | 3-layer MLP (`128 → 128 → 40`), BN, ReLU, Dropout `0.5` | `(N, 40)` logits | CE on `train_idx`; OGB Acc & Macro F1 |
| **GCN (3-layer)** | `x`, undirected `edge_index` | 3× `GCNConv(128)` + BN + ReLU + Dropout `0.5` | `(N, 40)` logits | CE on `train_idx`; OGB Acc & Macro F1 |
| **GCN Depth Ablation** | `x`, undirected `edge_index` | 2-layer vs. 3-layer vs. 5-layer `GCNConv` | `(N, 40)` logits | Test Acc vs. depth (over-smoothing check) |
| **GAT (4-head)** | `x`, undirected `edge_index` | 2× `GATConv(32×4)` + `BN` + `ELU` + `GATConv(40, h=1)` | `(N, 40)` + `α_ij` | CE on `train_idx`; OGB Acc, F1 & `α` dist |

### Key Design Choices

- **Structure-Blind MLP baseline first:** Directly isolates how many percentage points of accuracy come purely from citation topology vs. paper text embeddings.
- **Convert directed citations to undirected (`to_undirected`):** Papers both *cite* older foundational work and *get cited by* newer follow-ups; bidirectional message flow lets older and newer papers inform each other cleanly.
- **Official temporal split + `Evaluator('ogbn-arxiv')`:** Prevents anachronistic leakage (predicting 2016 papers using 2019 citations) and matches published OGB leaderboard metrics identically.
- **PyTorch 2.6+ safe-loading shim around `PygNodePropPredDataset`:** Prevents `weights_only=True` deserialization crashes across newer Colab runtimes while remaining seamless on PyTorch 2.4.
- **`BatchNorm1d` + `Dropout(0.5)` + `AdamW`:** Stabilizes variance across nodes with wildly different degrees (from 1 to 10,000+ citations).

## 5. Complexity & Model Assumptions

- **Time & Memory Complexity:** Full-batch message passing costs **$O(|E| \cdot d + |V| \cdot d^2)$** per GCN layer and **$O(|E| \cdot K \cdot d + |V| \cdot d^2)$** per GAT layer (storing per-edge attention weights raises GAT VRAM substantially over GCN).
- **Parameter Count:** Remarkably compact—`NodeMLP` (~38k), `GCN` (~38k), and `GAT` (~40k parameters)—because weights are shared across all 169,343 nodes!
- **Inductive Biases:** Strongly assumes **homophily** (papers cite papers in the same or neighboring CS areas) and local neighborhood informativeness within 2–3 hops.
- **Convergence Notes:** Full-batch training uses 1 giant gradient step per epoch, so `LR=0.01` (GCN/MLP) and `LR=0.005` (GAT) over `100–250` epochs converge smoothly with low wall-clock overhead on GPU.

## 6. Experimental Results & Diagnostic Visualizations

Executed locally on **NVIDIA GeForce GTX 1650 (CUDA 12.1)** with `FAST_MODE = True` (`HIDDEN_DIM = 64`, `EPOCHS = 100`, 2-layer 4-head `GAT` + `torch.cuda.empty_cache()` between runs to fit cleanly within 4 GB VRAM; official `ogbn-arxiv` temporal split and `Evaluator('ogbn-arxiv')`, `SEED = 42`).

| Model | Params | Train Time (s) | OGB Val Acc | OGB Test Acc | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_mlp` *(no graph)* | 15,272 | 3.00 | 0.5291 | 0.5094 | 0.2086 |
| `gcn_2layer` | — | — | — | 0.6709 | — |
| **`gcn_3layer`** | **15,272** | **20.82** | **0.6963** | **0.6892** | 0.4334 |
| `gcn_5layer` | — | — | — | 0.6818 | — |
| `gat_4head` *(2-layer, 4 heads)* | **11,192** | 64.97 | 0.6958 | 0.6865 | **0.4588** |

### Why Did X Happen?

- **Why did `gcn_3layer` gain `+17.98` Test Accuracy points and `+22.48` Macro F1 points over `baseline_mlp` with the *exact same 15,272 parameters*?** Weight sharing is identical, but citation edges propagate neighbor text embeddings across homophilic CS subfields—resolving ambiguous paper titles that embeddings alone misclassify.
- **Why did `gat_4head` win Macro F1 (`0.4588` vs. `0.4334`) with *27% fewer parameters* (`11,192`) despite taking 3× longer (`65s` vs. `21s`)?** Computing per-edge attention weights $\alpha_{ij}$ is more expensive than sparse normalized matmul, yet it down-weights noisy cross-topic citations and protects underrepresented CS categories.
- **Why did `gcn_5layer` drop below `gcn_3layer` (`0.6818` vs. `0.6892`)?** A textbook inverted-U **over-smoothing** curve: `2` layers under-explore the citation neighborhood (`0.6709`), `3` layers hit the sweet spot (`0.6892`), and `5` layers begin blending distinct paper representations together.
- **Why does the GAT attention histogram show distinct peaks near `~0.01`, `~0.33`, and `~0.50`?** Low-weight tails suppress noisy hub neighbors, while discrete modes reflect low-degree self-loop/citation neighborhoods (`1/2`, `1/3`) and selective high-weight edges reaching `~0.73` *(plotted from the 2-layer `GAT`'s 4-head `conv1` layer)*.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| Log–log degree distribution | Verify scale-free hub topology | Straight downward slope = heavy-tailed hubs justifying degree norm | Classic power-law citation graph spanning isolated papers to `400+` out-degree hubs |
| Sorted 40-class count chart | Inspect subfield imbalance | Steep drop-off explains gap between Accuracy and Macro F1 | Top 3 CS areas exceed 20k papers each while tail categories have `<500` papers |
| Temporal split bar chart | Confirm realistic forward-in-time evaluation | Train ≤2017, Val 2018, Test ≥2019 (zero leakage) | Realistic future-prediction split (~91k train / ~30k val / ~49k test) |
| Val accuracy curves | Track full-batch convergence across MLP/GCN/GAT | Clear separation above MLP proves graph signal value | `gat_4head` surges fastest (`~54%` vs. `41%` at Ep 10); both GNNs beat MLP by `+17–18` pts |
| GCN over-smoothing depth plot | Test if deeper message passing degrades accuracy | Peak at 2–3 layers followed by drop confirms over-smoothing | Textbook inverted-U: `2L=0.671` → `3L=0.689` (peak) → `5L=0.682` (drop) |
| GAT attention histogram (log) | Check if learned attention differs from uniform weights | Wide tail near `0` and `1` indicates selective neighbor weighting | Multi-modal spread (`0.00–0.73`) confirms selective attention beyond flat degree averaging |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs & Trade-Offs:**
  - *Depth (`2–3` vs. `5+`):* Deep plain GNNs lose node specificity via over-smoothing; add residual/JK connections before going deeper.
  - *`FAST_MODE=False` (`EPOCHS=250`):* Full-batch updates progress gradually; extra epochs reliably push OGB test accuracy higher.
  - *GAT Heads (`4–8`) & Attention Dropout (`0.2–0.5`):* More heads smooth attention variance at proportional edge-memory cost.
- **Limitations & Next Steps:** Current word2vec embeddings are static and ignore rich title/abstract text context. Strong next steps include **residual GCN / GATv2**, **`FLAG` node-feature adversarial augmentation**, **label reuse (`C&S` / Correct & Smooth)**, mini-batch **`NeighborLoader`** scaling, or coupling a fine-tuned language model encoder with GNN message passing.

## 8. Interview / Viva Q&A

### Project-Specific Questions

**Q1: Why is `ogbn-arxiv` a better benchmark than Cora?**
Cora has only 2,708 nodes with an unrealistic random split; `ogbn-arxiv` has 169k nodes, 1.16M edges, and a chronological split that reflects real-world deployment on future unseen papers.

**Q2: Why do our GNN models have roughly the same ~40k parameters as the simple MLP despite processing 1.16M edges?**
Just like CNN kernels share weights across pixels, GNNs reuse the same projection matrices $W^{(l)}$ at every node—graph edges determine *routing*, not parameter count.

### General Topic Interview Questions

**Q3: What is the core difference between GCN and GAT?**
GCN aggregates neighbors using fixed structural weights $\frac{1}{\sqrt{\tilde{d}_i \tilde{d}_j}}$ based solely on node degrees. GAT dynamically computes learned attention coefficients $\alpha_{ij}$ from node features, allowing it to up-weight informative edges and ignore noisy ones.

**Q4: Explain over-smoothing in GNNs and how to prevent it.**
Each layer averages features across one extra hop. Stacking many layers mixes nearly the entire graph together, collapsing all node embeddings into indistinguishable vectors. Fixes include shallow depths, **residual/initial-residual skip connections**, **JK-Nets**, **DropEdge**, and **PairNorm**.

**Q5: Contrast transductive vs. inductive graph learning.**
Transductive models see the full fixed graph (including test node features/edges without labels) during training. Inductive models (e.g., GraphSAGE) learn aggregator functions that generalize cleanly to completely unseen nodes and new graphs at inference time.

**Q6: Why add self-loops ($\tilde{A} = A + I$) in GCN?**
Without self-loops, updating node $i$ aggregates only its *neighbors* and discards node $i$'s own previous features at each layer.

**Q7: How do you train a GNN when a graph has tens of millions of nodes and cannot fit in GPU VRAM?**
Use mini-batch neighborhood sampling (`NeighborLoader` / GraphSAGE), subgraph clustering (`ClusterGCN`), or random-walk partitioning (`GraphSAINT`) to propagate over bounded $k$-hop batches.

**Q8: What is the difference between Spectral and Spatial GNNs?**
**Spectral GNNs** define convolutions via the eigendecomposition of the graph Laplacian (Fourier basis, tied to one fixed graph). **Spatial GNNs** aggregate directly over local neighborhoods (message passing), scaling to massive and inductive graphs.

**Q9: Why do standard CNNs fail on graph data?**
Graphs are non-Euclidean: nodes have arbitrary counts, no canonical ordering, and variable neighbor degrees—breaking CNNs' fixed-grid kernels. GNNs use **permutation-equivariant** symmetric aggregation (`sum`, `mean`, `max`, `softmax`).

**Q10: How does residual / initial-residual connection (`GCNII` / `JK-Net`) fight over-smoothing?**
Mixing the input features $H^{(0)}$ or earlier layer outputs back into deep layers preserves local node individuality even at `8–64` hops—preventing all embeddings from collapsing toward one constant vector.

**Q11: Why is edge/label leakage a subtle pitfall in graph benchmarks?**
Random node splits let test papers share edges directly with future/adjacent citations that wouldn't exist in production; **temporal splits** (like `ogbn-arxiv`) and masking test labels strictly out of message features avoid inflated scores.

## 9. Key Terms & Concepts

<table>
  <thead>
    <tr>
      <th>Concept</th>
      <th>Subtype / Variant</th>
      <th>Core Idea</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="2">Learning Regimes</td>
      <td>Transductive</td>
      <td>Fixed graph seen at training time (only train labels exposed to loss).</td>
    </tr>
    <tr>
      <td>Inductive</td>
      <td>Generalizes to unseen nodes or brand-new graphs at inference time.</td>
    </tr>
    <tr>
      <td rowspan="3">MPNN Layers</td>
      <td>GCN</td>
      <td>Fixed degree-normalized aggregation <i>D</i><sup>&minus;1/2</sup><i>A&#771;</i><i>D</i><sup>&minus;1/2</sup><i>HW</i>; fast homophilic smoothing.</td>
    </tr>
    <tr>
      <td>GAT (Multi-Head)</td>
      <td>Dynamic learned edge attention &alpha;<sub><i>ij</i></sub> weighting neighbors selectively.</td>
    </tr>
    <tr>
      <td>GraphSAGE / Sampling</td>
      <td>Fixed-size neighbor sampling enabling mini-batch training on huge graphs.</td>
    </tr>
    <tr>
      <td rowspan="3">Key Failure Modes &amp; Fixes</td>
      <td>Over-Smoothing</td>
      <td>Excess depth collapses node embeddings to nearly identical vectors.</td>
    </tr>
    <tr>
      <td>Residuals / JK-Net</td>
      <td>Skip connections preserve early local features at greater depths.</td>
    </tr>
    <tr>
      <td>DropEdge / PairNorm</td>
      <td>Randomly masks edges or rescales pairwise distances to resist collapse.</td>
    </tr>
    <tr>
      <td rowspan="2">Graph Properties</td>
      <td>Homophily</td>
      <td>Connected nodes tend to share labels (strong in citation networks).</td>
    </tr>
    <tr>
      <td>Degree Distribution</td>
      <td>Scale-free power law with massive hub nodes requiring normalization.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

### Folder Layout (Strictly Notebook-Only)

- `.gitignore`, `requirements.txt`, `README.md`, `walkthrough.ipynb`

### Quickstart

```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```
In Google Colab, Step 2 installs `torch_geometric` and `ogb`, enables PyTorch 2.6+ safe-loading compatibility for OGB checkpoints, and selects CUDA automatically.

### PyTorch Geometric ↔ TensorFlow/Keras Quick Reference

| Concept | PyTorch Geometric | TensorFlow / Keras Equivalent |
| :--- | :--- | :--- |
| Graph object | `Data(x, edge_index, y)` | Sparse adjacency + feature tensors |
| GCN / GAT layer | `GCNConv` / `GATConv` | Custom sparse message-passing layers |
| Official benchmark eval | `Evaluator("ogbn-arxiv")` | `SparseCategoricalAccuracy` |

### Runtime Outputs

- `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, `models/best_gnn.pt`
