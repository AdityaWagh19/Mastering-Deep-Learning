# 01-MLP-and-Training — Forest Cover Type Classification Lab

End-to-end PyTorch walkthrough covering **artificial neural networks, backpropagation from scratch, activation functions, initialization, optimizers, learning rate schedules, regularization, and training pipelines** on the **Forest Covertype** benchmark.

## Project Overview

- **Goal:** Predict the dominant forest cover type (7 tree-species classes) from cartographic variables for 30m × 30m patches of Roosevelt National Forest, Colorado.
- **Dataset:** Forest Covertype — Hugging Face `mstz/covertype` *(with automatic fallback to `sklearn.datasets.fetch_covtype`)* — **581,012 rows × 54 features** (10 continuous + 44 binary indicators), 7 classes.
- **Primary Metrics:** **Macro F1** (accounts for class imbalance) and **Accuracy**, alongside Cross-Entropy Loss.
- **Hardware:** Runs on CPU or single consumer GPU (`FAST_MODE=True` trains ablations on a stratified 60k subset for quick iteration; set `FAST_MODE=False` for full 581k rows).

## Syllabus Coverage (*Hands-On ML* Ch. 10–13)

| Chapter | Topics Covered in This Module |
| :--- | :--- |
| **Ch. 10 — Intro to ANNs** | Biological vs. artificial neurons, perceptron, logical ops, MLP & backpropagation (manual NumPy vs. autograd gradient check), regression vs. classification MLPs, Sequential / Functional / Subclassing model styles, callbacks / hooks, TensorBoard logging, tuning depth, width, LR & batch size |
| **Ch. 11 — Training DNNs** | Vanishing/exploding gradients, **Glorot (Xavier)** & **He** initialization, nonsaturating activations (`ReLU`, `LeakyReLU`, `ELU`, `GELU`, `SiLU`), **Batch Normalization**, gradient clipping, transfer learning & auxiliary-task pretraining notes, **Momentum, Nesterov, AdaGrad, RMSProp, Adam, Nadam, AdamW**, LR scheduling (step, exponential, cosine/1-cycle), **L1/L2**, **Dropout**, **Monte Carlo (MC) Dropout** uncertainty, **max-norm** weight constraint |
| **Ch. 12 — Custom Models & Training** | Tensor operations & NumPy interop, custom loss functions, custom layers & metrics, `nn.Module` subclassing, internal losses/regularizers, autodiff (`loss.backward()` / `torch.autograd.grad`), custom training loops, graph compilation (`torch.compile` ↔ `tf.function`) |
| **Ch. 13 — Data Loading & Preprocessing** | `Dataset` / `DataLoader` chaining, shuffling, worker prefetching, serialization (Parquet / WebDataset / `.pt`), numerical scaling, one-hot vs. learned embeddings for categorical inputs, reproducible pipelines |

### PyTorch ↔ TensorFlow/Keras Concept Map

| Keras / TensorFlow | PyTorch Equivalent |
| :--- | :--- |
| `tf.keras.Sequential` | `nn.Sequential` |
| Functional API (`Input` → graph) | Explicit `forward()` DAG in `nn.Module` |
| Subclassing API (`keras.Model`) | `class MyNet(nn.Module)` |
| `tf.GradientTape` | `loss.backward()` / `torch.autograd.grad` |
| `tf.function` / AutoGraph | `torch.compile(model)` |
| `tf.data.Dataset.prefetch()` | `DataLoader(..., num_workers, pin_memory)` |
| `TFRecord` + Protobuf | Parquet / WebDataset / `safetensors` |
| `ModelCheckpoint`, `EarlyStopping`, `TensorBoard` | Training loop hooks + `torch.utils.tensorboard.SummaryWriter` |
| `kernel_constraint=max_norm(...)` | Post-step projection `param.renorm_(p=2, dim=0, maxnorm=c)` |

## Repository Layout

This folder is strictly **notebook-only and self-contained**:

- `.gitignore` — ignores virtualenvs, raw/processed data, caches, checkpoints, and weights >50 MB
- `requirements.txt` — Python dependencies
- `README.md` — this guide
- `walkthrough.ipynb` — full 8-step interactive experiment notebook

## Quickstart

**Local Jupyter**
```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

**Google Colab**
Upload or open `walkthrough.ipynb` directly in Colab — Step 2 detects `google.colab`, installs required packages, checks Kaggle credentials if needed, configures `SEED = 42`, and selects CUDA automatically.

## Expected Outputs (after running)

- `outputs/01_eda.png` — class balance, continuous feature distributions & correlation heatmap
- `outputs/02_eval.png` — activation/optimizer ablation curves, confusion matrix & MC Dropout uncertainty histogram
- `outputs/metrics.json` — structured metrics for baseline and all ablation submodels
- `models/best_mlp.pt` — lightweight best checkpoint (ignored by git if large)
