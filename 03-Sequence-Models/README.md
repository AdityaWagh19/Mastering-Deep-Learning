# 03-Sequence-Models — Multivariate Weather Forecasting (RNN, LSTM, GRU)

End-to-end PyTorch sequence modeling project comparing **Naive Persistence / Linear Baseline → Vanilla RNN → Stacked LSTM (with LayerNorm) → GRU → Direct Multi-Step Conv1D-BiGRU Forecaster** on the **Jena Climate 2009–2016** meteorological time series.

## Project Overview

- **Goal:** Forecast future ambient temperature `T (degC)` from a multivariate historical window (14 weather sensors + cyclical time/wind features).
- **Dataset:** **Jena Climate 2009–2016** — Kaggle CLI `mnassrib/jena-climate` — **420,551 rows × 15 columns** recorded every 10 minutes (resampled cleanly to hourly steps for multi-day lookback windows).
- **Primary Metrics:** **MAE (°C)**, **RMSE (°C)**, and **BPTT Gradient-Norm Diagnostics** (exposing vanishing gradients in vanilla RNN vs. gated memory cells).

## Syllabus Coverage (*Hands-On ML* Ch. 15 & Ch. 16 part 1)

| Chapter | Topics Covered in This Module |
| :--- | :--- |
| **Ch. 15 — Sequences Using RNNs & CNNs** | Recurrent neurons, memory cells, seq-to-vec / seq-to-seq / vec-to-seq patterns, backpropagation through time (BPTT), naive baseline metrics, **SimpleRNN**, **deep stacked RNNs**, **multi-step forecasting** (direct vs. recursive), unstable/vanishing gradients, **LayerNorm**, gradient clipping, **LSTM**, **GRU**, **Conv1D** temporal feature extraction (WaveNet intuition) |
| **Ch. 16 (Part 1) — NLP with RNNs** | Character-level RNN (Char-RNN) concepts, sequential dataset splitting & sliding-window chopping, stateful vs. stateless RNNs, padding/masking for variable-length sequences, reusing pretrained embeddings, **Bidirectional RNNs**, encoder–decoder seq2seq, **beam search** decoding |

### PyTorch ↔ TensorFlow/Keras Concept Map

| Keras / TensorFlow | PyTorch Equivalent |
| :--- | :--- |
| `SimpleRNN(h, return_sequences=True)` | `nn.RNN(in, h, batch_first=True)` |
| `LSTM` / `GRU` (`stateful=True`) | `nn.LSTM` / `nn.GRU` passing `(h_n, c_n)` manually between batches |
| `Bidirectional(GRU(h))` | `nn.GRU(..., bidirectional=True)` |
| `Masking(mask_value=0)` | `pack_padded_sequence` / attention `key_padding_mask` |
| `Conv1D(filters, k, padding="causal")` | Left-padded `nn.Conv1d` |
| `tf.data.Dataset.window()` | Custom PyTorch sliding-window `Dataset` |

## Repository Layout

Strictly **notebook-only and self-contained**: `.gitignore`, `requirements.txt`, `README.md`, `walkthrough.ipynb`.

## Quickstart

Ensure Kaggle credentials are available via `~/.kaggle/access_token`, `KAGGLE_API_TOKEN`, or `~/.kaggle/kaggle.json` (in Google Colab, Step 2 prompts upload automatically).

```bash
pip install -r requirements.txt
kaggle datasets download -d mnassrib/jena-climate -p data/raw --unzip
jupyter lab walkthrough.ipynb
```

## Expected Outputs (after running)

- `outputs/01_eda.png` — temperature seasonality, sensor correlations & diurnal/wind-vector checks
- `outputs/02_eval.png` — forecast overlays, BPTT gradient-norm comparison (RNN vs. LSTM vs. GRU) & multi-step horizon MAE curve
- `outputs/metrics.json` — MAE/RMSE across all models and horizons
- `models/best_seq.pt` — checkpoint of the best forecasting model
