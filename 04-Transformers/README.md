# 04-Transformers — Neural Machine Translation from Scratch (EN → DE)

End-to-end PyTorch implementation of ***Attention Is All You Need*** (Vaswani et al., 2017) built **completely from scratch**—scaled dot-product attention, multi-head self-attention, causal masking, cross-attention, positional encoding, encoder/decoder stacks, warmup scheduling, greedy & beam search decoding, and attention heatmap visualization—benchmarked against a **BiGRU Seq2Seq baseline (no attention)** on **Multi30k (EN–DE)**.

## Project Overview

- **Goal:** Translate concise English image captions into German and quantify the leap from recurrent seq2seq to full encoder–decoder Transformers.
- **Dataset:** **Multi30k (EN–DE)** — Hugging Face `bentrevett/multi30k` — **31,014 parallel sentence pairs** (`29,000 train / 1,014 val / 1,000 test`).
- **Primary Metrics:** **Token Cross-Entropy Loss / Perplexity** and **Corpus BLEU (`sacrebleu`)**, comparing greedy vs. beam search decoding.

## Syllabus Coverage (*Hands-On ML* Ch. 16 part 2)

- **Attention mechanisms:** additive (Bahdanau) vs. multiplicative (Luong) vs. scaled dot-product attention, **visual attention** intuition, alignment interpretability
- **The Transformer architecture:** **sinusoidal positional encoding**, **Multi-Head Self-Attention**, **padding & causal look-ahead masks**, **Encoder** stack, **Decoder** stack with **cross-attention**, residual connections & **LayerNorm**, feed-forward sublayers, label smoothing, Noam warmup LR schedule
- **Decoding & modern LLMs:** autoregressive **greedy decoding** vs. **beam search**, plus notes on modern innovations (**BERT**, **GPT**, **T5**, **RoPE**, **RMSNorm**, **KV-cache**, **FlashAttention**, **SwiGLU**)

### PyTorch ↔ TensorFlow/Keras Concept Map

| Keras / TensorFlow | PyTorch Equivalent |
| :--- | :--- |
| `layers.MultiHeadAttention` | Custom `MultiHeadAttention` (or `nn.MultiheadAttention`) |
| `layers.LayerNormalization` | `nn.LayerNorm` |
| `tf.linalg.band_part` (causal mask) | `torch.triu(torch.ones(...), diagonal=1).bool()` |
| `tf.keras.optimizers.schedules.LearningRateSchedule` | Custom Noam warmup lambda / `LambdaLR` |
| `SparseCategoricalCrossentropy(from_logits=True)` | `nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=0.1)` |

## Repository Layout

Strictly **notebook-only and self-contained**: `.gitignore`, `requirements.txt`, `README.md`, `walkthrough.ipynb`.

## Quickstart

```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```
No Kaggle credentials or deprecated `torchtext` required — loads directly from Hugging Face `bentrevett/multi30k` with a pure-Python tokenizer.

## Expected Outputs (after running)

- `outputs/01_eda.png` — EN/DE sentence length distributions, length correlation & top vocabulary frequencies
- `outputs/02_eval.png` — training/validation perplexity curves, BLEU comparison bar chart & **cross-attention alignment heatmap**
- `outputs/metrics.json` — perplexity, BLEU (greedy & beam), and sample translations
- `models/best_transformer.pt` — checkpoint of the from-scratch Transformer
