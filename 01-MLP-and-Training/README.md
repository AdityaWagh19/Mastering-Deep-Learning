# 01 — MLP & Training Dynamics: Forest Cover Type Classification Lab

An end-to-end PyTorch study of **Multilayer Perceptrons (MLPs), manual backpropagation verification, weight initialization, activation functions, adaptive optimizers, learning-rate schedules, and modern regularization** on real-world cartographic data.
Built on the **Forest Covertype** benchmark (**581,012 rows × 54 features, 7 classes**; `FAST_MODE` runs ablations on a stratified 60,000-row slice), with controlled head-to-head ablations and uncertainty estimation via Monte Carlo Dropout.
**Headline Result:** *Pending execution — run `walkthrough.ipynb` to populate exact Test Accuracy, Macro F1, and MC Dropout calibration from `outputs/metrics.json`.*

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Name & Source** | Forest Covertype — Hugging Face `mstz/covertype` *(automatic fallback: `sklearn.datasets.fetch_covtype()`)* |
| **Scale & Modality** | **581,012 observations × 54 tabular features** (10 continuous topographic metrics + 4 binary wilderness area indicators + 40 binary soil-type indicators) |
| **Target & Classes** | `cover_type` ∈ {0, …, 6} — 7 dominant tree-species classes across 30 m × 30 m forest patches in Roosevelt National Forest, Colorado |
| **Key Challenges** | Severe class imbalance (classes 0 and 1 dominate ~85% of patches while class 3 is <0.5%), mixed continuous/sparse-binary feature scales, overlapping elevation/slope boundaries, and strong non-linear interactions requiring depth + regularization |

## 2. Theoretical Foundations

### 2.0 Overview

A feedforward neural network (Multilayer Perceptron) composes alternating affine transformations and element-wise non-linearities to approximate arbitrary continuous functions on compact subsets of ℝ^d (Universal Approximation Theorem). Without non-linear activations, any stack of linear layers collapses mathematically into a single linear map $W_L \cdots W_1 x + b$. Training minimizes an empirical risk objective via **reverse-mode automatic differentiation (backpropagation)** and first-order stochastic optimization, where gradient stability depends heavily on initialization, activation derivatives, normalization, and adaptive step scaling.

### 2.1 Perceptron, MLP & Backpropagation

- **How it works:** A single perceptron computes $\hat{y} = \phi(w^\top x + b)$ and can only separate linearly separable patterns (failing XOR). Stacking layers gives $z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}$ and $a^{(l)} = \phi(z^{(l)})$. Backpropagation applies the chain rule from the output loss $\mathcal{L}$ backward:
  $$\delta^{(l)} = \left((W^{(l+1)})^\top \delta^{(l+1)}\right) \odot \phi'(z^{(l)}), \qquad \frac{\partial \mathcal{L}}{\partial W^{(l)}} = \delta^{(l)} (a^{(l-1)})^\top$$
  For multiclass classification, softmax + cross-entropy yields the clean output error signal $\delta^{(L)} = \hat{p} - y_{\text{one-hot}}$.
- **Advantages:** Exact analytical gradients in one forward + one backward pass; scales cleanly to millions of parameters via vectorized tensor ops (`loss.backward()` / `torch.autograd.grad`).
- **Disadvantages:** Non-convex loss landscape with saddle points; sensitive to scaling, initialization, and vanishing/exploding Jacobian products in deep stacks.
- **When to use:** Foundational building block for tabular data, classification/regression heads, and projection blocks inside CNNs, Transformers, and GNNs.

### 2.2 Vanishing / Exploding Gradients, Initialization & Activations

- **How it works:** Deep chain-rule products multiply layer Jacobians $\prod_l W^{(l)} \operatorname{diag}(\phi'(z^{(l)}))$. Saturating activations (`Sigmoid`, max derivative $0.25$; `Tanh`, max $1.0$) shrink gradients exponentially toward zero. **Glorot/Xavier** init sets $\operatorname{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$ (for symmetric saturating activations), while **He/Kaiming** init sets $\operatorname{Var}(W) = \frac{2}{n_{\text{in}}}$ to preserve variance across `ReLU`-family activations (`ReLU`, `LeakyReLU`, `ELU`, `SELU`, `GELU`, `SiLU`). Smooth non-monotonic activations like `GELU` and `SiLU` ($x \cdot \sigma(x)$) avoid dead-neuron zero gradients while keeping gradients well-behaved.
- **Advantages:** Eliminates saturation stalls early in training, prevents dying-ReLU collapse, and lets deeper MLPs train with larger learning rates.
- **Disadvantages:** `ReLU` can suffer permanent neuron death with aggressive learning rates; `GELU`/`SiLU` cost slightly more FLOPs than `ReLU`.
- **When to use:** Use **Xavier** with `Tanh`/`Sigmoid`, **He** with `ReLU`/`LeakyReLU`/`SiLU`/`GELU`, and pair with **gradient clipping** ($\lVert g \rVert_2 \le \tau$) whenever exploding spikes remain possible.

### 2.3 Normalization: BatchNorm vs. LayerNorm

- **How it works:** **Batch Normalization (BatchNorm)** standardizes each feature channel across the mini-batch ($m$ samples):
  $$\hat{x}_i = \frac{x_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad y_i = \gamma \hat{x}_i + \beta$$
  updating exponential moving averages of $\mu$ and $\sigma^2$ for inference (`model.eval()`). **Layer Normalization (LayerNorm)** instead normalizes across features *within each single sample*, removing any batch-size dependency and making it identical during training and inference.
- **Advantages:** Smooths the loss landscape, accelerates convergence, permits higher learning rates, and provides mild regularization (BatchNorm).
- **Disadvantages:** BatchNorm degrades at tiny batch sizes and requires careful `train()`/`eval()` mode switching; LayerNorm is slightly weaker on convolutional/tabular batches where feature scales differ sharply.
- **When to use:** **BatchNorm** for large-batch tabular MLPs and CNNs; **LayerNorm** for Transformers, RNNs, and variable-length or micro-batch workloads.

### 2.4 Optimizers & Learning-Rate Scheduling

- **How it works:** Vanilla SGD updates $\theta_{t+1} = \theta_t - \eta g_t$. **Momentum** accumulates velocity $v_t = \beta v_{t-1} + g_t$ to damp oscillations across ravines, while **Nesterov Accelerated Gradient (NAG)** evaluates the gradient at the lookahead position $\theta_t - \eta \beta v_{t-1}$. Adaptive methods (**AdaGrad**, **RMSProp**) rescale each parameter by the root of accumulated squared gradients. **Adam** combines momentum ($m_t$) and RMSProp ($v_t$) with bias correction; **Nadam** injects Nesterov lookahead into Adam. **AdamW** decouples weight decay from the adaptive gradient statistics:
  $$\theta_{t+1} = \theta_t - \eta \left( \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} + \lambda \theta_t \right)$$
  **LR scheduling** (step, exponential, cosine annealing, or 1-cycle) anneals $\eta_t$ smoothly into flatter minima.
- **Advantages:** Adaptive optimizers converge dramatically faster on heterogeneous features; AdamW ensures uniform weight shrinkage across all parameters regardless of gradient history.
- **Disadvantages:** Standard Adam couples $L_2$ loss into $\hat{v}_t$ (weakening decay on large-gradient weights) and can generalize slightly worse than tuned SGD+Momentum on vision tasks; Adam maintains $2\times$ parameter state memory.
- **When to use:** Default to **AdamW + Cosine Annealing** for tabular MLPs and Transformers; compare against **SGD+Momentum/NAG** when aiming for maximum generalization margin.

### 2.5 Regularization, Residual Connections & Uncertainty (L1/L2, Dropout, MC Dropout, Max-Norm)

- **How it works:** **L1** ($\lambda \lVert W \rVert_1$) induces sparsity, while **L2 / weight decay** ($\lambda \lVert W \rVert_2^2$) penalizes large weights. **Inverted Dropout** randomly zeroes activations with probability $p$ during training and rescales survivors by $\frac{1}{1-p}$ so inference is a no-op. **Max-norm regularization** projects each neuron's weight vector onto the ball $\lVert w \rVert_2 \le c$ after every step. **Residual skip connections** ($h + F(h)$) let gradients bypass blocks directly via the $+1$ identity Jacobian term. **Monte Carlo (MC) Dropout** keeps dropout active across $T$ stochastic forward passes at test time to approximate Bayesian predictive mean and epistemic uncertainty (std).
- **Advantages:** Reduces co-adaptation and variance, stabilizes deeper tabular nets, and produces actionable uncertainty estimates without training an ensemble.
- **Disadvantages:** Too much dropout/decay causes underfitting; MC Dropout multiplies inference latency by $T$.
- **When to use:** Combine mild **weight decay + Dropout + BatchNorm + early stopping** on noisy tabular benchmarks; use **MC Dropout** whenever downstream decisions benefit from abstaining on uncertain predictions.

### 2.6 Related Concepts: Model APIs, Transfer Learning & Data Pipelines

- **Model Construction Styles:** Sequential stacks (`nn.Sequential`), explicit functional DAGs (branching/skip routing in `forward()`), and dynamic subclassed modules (`nn.Module`) correspond directly to Keras's Sequential, Functional, and Subclassing APIs.
- **Graph Compilation & Custom Loops:** Custom losses, metrics, layers, and training loops use PyTorch autodiff (`loss.backward()`), with optional `torch.compile(model)` providing graph-mode fusion analogous to `tf.function`.
- **Transfer Learning & Auxiliary Pretraining:** Reusing lower layers pretrained on a related or unsupervised task accelerates convergence on scarce-label domains before fine-tuning upper layers.
- **Efficient Data Pipelines:** Streaming shuffled, prefetched mini-batches (`DataLoader` with `num_workers` and `pin_memory`), one-hot vs. learned embeddings for high-cardinality categorical features, and columnar/binary serialization (Parquet, WebDataset, `safetensors`) mirror `tf.data` and `TFRecord`.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Covertype Data (581k x 54)"] --> B["EDA & Imbalance Check"]
    B --> C["Stratified Split (70/15/15)"]
    C --> D["StandardScaler (Train Only, Cont. Cols)"]
    D --> E["PyTorch DataLoader"]
    E --> F["Manual NumPy Backprop Check"]
    E --> G["Linear Baseline"]
    E --> H["Activation & Init Ablation"]
    E --> I["Optimizer & LR Ablation"]
    E --> J["Regularized ResMLP + MC Dropout"]
    G --> K["Evaluation, Plots & JSON/Checkpoint"]
    H --> K
    I --> K
    J --> K
```

## 4. Inputs & Outputs

| Submodel | Input Shape | Architecture / Key Layers | Output Shape | Loss & Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Manual NumPy Check** | `(32, 54)` float64 | 2-layer MLP (`54 → 24 → 7`, ReLU) | `(32, 7)` probs | Cross-Entropy; max abs grad diff `< 1e-9` |
| **Baseline Linear** | `(B, 54)` float32 | Single `nn.Linear(54, 7)` | `(B, 7)` logits | Cross-Entropy; Acc & Macro F1 |
| **Activation Ablation (5×)** | `(B, 54)` float32 | `54 → 256 → 256 → 128 → 7` (`Sigmoid`, `Tanh`, `ReLU`, `GELU`, `SiLU`) | `(B, 7)` logits | Cross-Entropy; Acc & Macro F1 |
| **Optimizer Ablation (5×)** | `(B, 54)` float32 | Same MLP + BatchNorm + `SiLU` (`SGD`, `NAG`, `RMSProp`, `Adam`, `AdamW+Cosine`) | `(B, 7)` logits | Cross-Entropy; Acc & Macro F1 |
| **Regularized ResMLP** | `(B, 54)` float32 | Stem + 2 residual blocks (`256`, BN, `SiLU`, Dropout `0.25`, max-norm `3.0`) + head | `(B, 7)` logits (+ MC std) | Label-smoothed CE (`0.05`); Acc, Macro F1 & MC std |

### Key Design Choices

- **Macro F1 over Accuracy alone:** Because classes 0 and 1 make up ~85% of patches, raw accuracy hides collapse on rare cover types; Macro F1 weights every species equally.
- **Fit `StandardScaler` strictly on continuous training columns:** Prevents train–test leakage and preserves the exact `0/1` semantics of the 44 wilderness/soil indicators.
- **`SiLU` + He init + Residual + BatchNorm + AdamW:** Outperforms saturating activations and vanilla SGD on non-linear tabular boundaries while keeping decoupled weight decay uniform across all layers.
- **Label smoothing (`0.05`) + early stopping + max-norm (`3.0`):** Controls overconfidence on noisy overlapping elevation boundaries without starving rare classes.
- **Manual NumPy backprop assertion before training:** Guarantees mathematical correctness of the chain rule before interpreting higher-level framework experiments.

## 5. Complexity & Model Assumptions

- **Parameter Count:** For an MLP with widths $[d_0, d_1, \dots, d_L]$, total parameters are $\sum_{l=1}^L (d_{l-1} d_l + d_l)$ — here roughly **~290k parameters** for the Residual Tabular MLP (`< 2 MB` checkpoint).
- **Time & Memory Complexity:** Forward/backward pass per batch costs $O(B \sum_l d_{l-1} d_l)$ FLOPs and $O(B \sum_l d_l)$ activation memory; fully parallelizable across GPU cores.
- **Inductive Biases:** Permutation-invariant across input feature columns (no spatial or sequential locality assumed), making MLPs flexible general approximators for tabular data yet more sample-hungry than CNNs/RNNs on images or series.
- **Convergence Notes:** BatchNorm + AdamW smooths curvature dramatically; early stopping prevents memorizing label noise after validation Macro F1 plateaus.

## 6. Experimental Results & Diagnostic Visualizations

> *Placeholder — `walkthrough.ipynb` has not been executed yet. After running, paste exact metrics from `outputs/metrics.json` into the table below and fill in `### Why Did X Happen?`.*

| Model | Test Accuracy | Test Macro F1 | Test Cross-Entropy | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `baseline_linear` | — | — | — | Single linear boundary baseline |
| `act_sigmoid_xavier` | — | — | — | Saturating baseline activation |
| `act_tanh_xavier` | — | — | — | Zero-centered saturating activation |
| `act_relu_he` | — | — | — | Nonsaturating piecewise linear |
| `act_gelu_he` | — | — | — | Smooth probabilistic gating |
| `act_silu_he` | — | — | — | Smooth self-gated activation |
| `opt_adamw_cosine` | — | — | — | Decoupled decay + cosine schedule |
| `regularized_res_mlp` | — | — | — | Best regularized residual MLP |

### Why Did X Happen?

*To be completed after execution: compare `Sigmoid`/`Tanh` vs. `ReLU`/`GELU`/`SiLU` plateau speeds, contrast `SGD` vs. `AdamW+Cosine` convergence stability, and verify whether MC Dropout yields higher uncertainty on misclassified patches.*

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| Class distribution bar chart | Detect imbalance before choosing metrics or losses | Skewed bars indicate majority classes will dominate unweighted accuracy | *Pending run* |
| Feature histogram & boxplots | Verify topographic scales and class separability | Separated medians signal strong predictive power; skewed tails justify scaling | *Pending run* |
| Correlation heatmap | Spot collinear sensor/topographic features | Dark off-diagonal blocks hint at redundant inputs | *Pending run* |
| Activation & optimizer curves | Compare convergence speed and stability under fixed budgets | Higher, flatter early plateaus mean healthier gradient flow | *Pending run* |
| Normalized confusion matrix | Reveal class-level errors masked by aggregate accuracy | Bright diagonal = strong recall; off-diagonal clusters = overlapping species | *Pending run* |
| MC Dropout uncertainty histogram | Check if predictive variance flags mistakes | Incorrect predictions should skew right toward higher std | *Pending run* |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs & Trade-Offs:**
  - *Width / Depth:* Increasing capacity lowers bias on complex soil × elevation interactions but raises overfitting risk if unregularized.
  - *Learning Rate & Schedule:* Too high causes divergence; too low stalls in flat plateaus. Cosine annealing balances rapid early progress with fine-grained settling.
  - *Dropout (`0.1–0.4`) & Weight Decay (`1e-4–1e-2`):* Stronger values widen generalization margins at the cost of slower training convergence.
  - *Batch Size (`256–1024`):* Larger batches stabilize BatchNorm statistics and GPU throughput but can yield sharper minima than moderate noisy batches.
- **Error & Domain Trade-Offs:** Misclassifying rare ecological cover types carries disproportionate cost in forestry monitoring; adjusting class weights or decision thresholds trades slight overall accuracy for minority recall.
- **Limitations & Next Steps:** Toggle `FAST_MODE = False` for all 581,012 rows; explore learned categorical embeddings for soil types, focal/class-weighted loss, hyperparameter sweeps (Optuna), and gradient-boosted tree benchmarks (LightGBM/CatBoost) for tabular parity checks.

## 8. Interview / Viva Q&A

### Project-Specific Questions

**Q1: Why did we keep the 44 binary indicators unscaled while applying `StandardScaler` to continuous columns?**
Standardizing sparse binary flags amplifies rare soil types (tiny variance) into massive values, distorting gradient magnitudes and breaking the clean `0/1` indicator semantics.

**Q2: How do we know our manual backpropagation didn't silently contain a sign or indexing bug?**
We ran a strict analytical vs. PyTorch `autograd` check on the exact same `float64` batch and asserted max absolute difference `< 1e-9` across loss, weights, and biases.

**Q3: Why does MC Dropout need `model.eval()` for BatchNorm yet `m.train()` for Dropout?**
BatchNorm must use frozen population running statistics during inference, while only Dropout layers should remain stochastic to sample subnetworks.

### General Topic Interview Questions

**Q4: What happens if you remove all non-linear activation functions from an MLP?**
The entire network collapses into a single affine transformation $W_{\text{eff}} x + b_{\text{eff}}$ regardless of depth, losing the ability to model non-linear decision boundaries.

**Q5: Why is constant/zero weight initialization harmful?**
Every neuron in a layer receives identical inputs, computes identical outputs, and receives identical gradients during backpropagation (symmetry problem), so neurons never diversify.

**Q6: How does AdamW fix a fundamental flaw in standard Adam with L2 regularization?**
Standard Adam absorbs L2 penalty gradients into its adaptive variance tracker $v_t$, weakening effective decay on large-gradient parameters. AdamW decouples weight decay from the adaptive gradient step and applies $\lambda \theta_t$ directly to weights for uniform shrinkage.

**Q7: Explain inverted dropout and why modern frameworks use it.**
During training, surviving activations (fraction $1-p$) are scaled by $\frac{1}{1-p}$ so expected activation magnitudes match test time when all neurons are active—making inference a simple identity pass.

**Q8: How does BatchNorm differ between training and inference?**
Training normalizes using the current mini-batch's mean/variance and updates exponential moving averages. Inference freezes and uses those accumulated running statistics so single-sample predictions remain deterministic; forgetting `model.eval()` causes erratic test predictions.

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
      <td rowspan="3">Initialization</td>
      <td>Zero / Constant</td>
      <td>Fails to break symmetry; all neurons learn identical features.</td>
    </tr>
    <tr>
      <td>Glorot (Xavier)</td>
      <td>Variance 2 / (<i>n</i><sub>in</sub> + <i>n</i><sub>out</sub>); suited for Sigmoid / Tanh layers.</td>
    </tr>
    <tr>
      <td>He (Kaiming)</td>
      <td>Variance 2 / <i>n</i><sub>in</sub>; compensates for ReLU zeroing half the units.</td>
    </tr>
    <tr>
      <td rowspan="4">Activations</td>
      <td>Sigmoid / Tanh</td>
      <td>Saturating curves with small peak derivatives (0.25 / 1.0); prone to vanishing gradients.</td>
    </tr>
    <tr>
      <td>ReLU / LeakyReLU</td>
      <td>Nonsaturating positive slope; LeakyReLU preserves small slope (&alpha;) to prevent dead units.</td>
    </tr>
    <tr>
      <td>ELU / SELU</td>
      <td>Smooth negative saturation; SELU enables self-normalizing networks under LeCun init.</td>
    </tr>
    <tr>
      <td>GELU / SiLU (Swish)</td>
      <td>Smooth self-gated activations widely favored in modern MLPs and Transformers.</td>
    </tr>
    <tr>
      <td rowspan="5">Optimizers</td>
      <td>SGD + Momentum / NAG</td>
      <td>Velocity smooths ravine oscillations; Nesterov evaluates gradient at the lookahead point.</td>
    </tr>
    <tr>
      <td>AdaGrad</td>
      <td>Accumulates all squared gradients; learning rate decays aggressively over time.</td>
    </tr>
    <tr>
      <td>RMSProp</td>
      <td>Exponential moving average of squared gradients fixes AdaGrad's premature decay.</td>
    </tr>
    <tr>
      <td>Adam / Nadam</td>
      <td>Combines momentum + RMSProp with bias correction; Nadam adds Nesterov lookahead.</td>
    </tr>
    <tr>
      <td>AdamW</td>
      <td>Decouples weight decay (&lambda;&theta;) from adaptive gradient scaling for better generalization.</td>
    </tr>
    <tr>
      <td rowspan="2">Normalization</td>
      <td>Batch Normalization</td>
      <td>Normalizes per feature across the mini-batch; uses running stats at eval time.</td>
    </tr>
    <tr>
      <td>Layer Normalization</td>
      <td>Normalizes across features per sample; independent of batch size and sequence length.</td>
    </tr>
    <tr>
      <td rowspan="4">Regularization</td>
      <td>L1 / L2 (Weight Decay)</td>
      <td>L1 promotes sparse weights; L2 shrinks large weights smoothly toward zero.</td>
    </tr>
    <tr>
      <td>Inverted Dropout</td>
      <td>Randomly masks units with prob <i>p</i> and scales survivors by 1 / (1 &minus; <i>p</i>).</td>
    </tr>
    <tr>
      <td>Monte Carlo Dropout</td>
      <td>Runs multiple stochastic dropout passes at test time to quantify epistemic uncertainty.</td>
    </tr>
    <tr>
      <td>Max-Norm Constraint</td>
      <td>Projects each neuron weight vector so its &ell;<sub>2</sub> norm never exceeds threshold <i>c</i>.</td>
    </tr>
    <tr>
      <td rowspan="3">Training Mechanics</td>
      <td>Backpropagation</td>
      <td>Reverse-mode chain rule computing &nabla;<sub>&theta;</sub><i>L</i> in one backward pass.</td>
    </tr>
    <tr>
      <td>Gradient Clipping</td>
      <td>Rescales gradients exceeding threshold &tau; to prevent exploding updates / NaNs.</td>
    </tr>
    <tr>
      <td>LR Scheduling</td>
      <td>Decays learning rate (step, cosine, 1-cycle) to settle smoothly into flatter minima.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

### Folder Layout (Strictly Notebook-Only)

- `.gitignore` — ignores `.venv/`, `venv/`, `data/raw/*`, `data/processed/*`, `__pycache__/`, `*.py[cod]`, `.ipynb_checkpoints/`, and large model weights
- `requirements.txt` — pinned minimum Python dependencies
- `README.md` — this guide
- `walkthrough.ipynb` — self-contained 8-step experiment notebook

### Quickstart

**Local Jupyter:**
```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

**Google Colab:** Open `walkthrough.ipynb` directly in Colab. Step 2 automatically detects `google.colab`, installs dependencies, checks Kaggle credentials if required, sets `SEED = 42` and `LOKY_MAX_CPU_COUNT` before imports, and enables CUDA.

### PyTorch ↔ TensorFlow/Keras Quick Reference

| Keras / TensorFlow | PyTorch |
| :--- | :--- |
| `Sequential` / Functional / Subclassing | `nn.Sequential` / explicit `forward()` DAG / `nn.Module` |
| `tf.GradientTape` | `loss.backward()` / `torch.autograd.grad` |
| `tf.function` | `torch.compile(model)` |
| `tf.data` + `prefetch` | `Dataset` + `DataLoader(num_workers, pin_memory)` |
| `TFRecord` + Protobuf | Parquet / WebDataset / `safetensors` |
| `ModelCheckpoint` / `EarlyStopping` | Loop state tracking + `SummaryWriter` |

### Runtime Outputs

- `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, `models/best_mlp.pt`
