# 04 — Transformers from Scratch: EN → DE Neural Machine Translation

A complete from-scratch PyTorch implementation of the **Encoder–Decoder Transformer** (*Attention Is All You Need*)—building **scaled dot-product attention, multi-head self-attention, causal masking, cross-attention, sinusoidal positional encoding, Noam warmup scheduling, label smoothing, and greedy vs. beam search decoding**—benchmarked directly against a **non-attention BiGRU Seq2Seq baseline**.
Trained on **Multi30k (EN–DE)** (**31,014 parallel caption pairs**: `29,000 train / 1,014 val / 1,000 test`) using a pure-Python tokenizer with zero legacy `torchtext` dependencies.
**Headline Result:** **22.73 Test Corpus BLEU | 7.821 Val Perplexity** (`transformer_beam3`, 200 Multi30k test pairs, 10 epochs, CUDA) — **+16.33 BLEU** over the non-attention BiGRU baseline (`6.40 BLEU / 19.545 PPL`) and **+4.40 BLEU** over greedy decoding (`18.33`).

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Name & Source** | Multi30k (EN–DE) — Hugging Face `bentrevett/multi30k` |
| **Scale & Modality** | **31,014 parallel English–German sentence pairs** (`29,000 train / 1,014 val / 1,000 test`) |
| **Target & Task** | Autoregressive sequence-to-sequence translation: English caption → German token sequence (`<bos> … <eos>`) |
| **Key Challenges** | Word-order reordering between English and German (e.g., verb-final subordinate clauses), rich German morphology / compound nouns causing `<unk>` OOVs, and exposure bias between teacher-forced training and autoregressive decoding |

## 2. Theoretical Foundations

### 2.0 Overview

Recurrent seq2seq models compress an entire source sentence into a single fixed-length hidden vector, creating an **information bottleneck** and enforcing strictly sequential $O(T)$ computation. **Attention mechanisms** (first additive **Bahdanau** and multiplicative **Luong**, plus **visual attention** for image captioning) let the decoder query *every* encoder state dynamically at each step. The **Transformer** removes recurrence completely: every token directly attends to every other token in $O(1)$ path length, enabling massive GPU parallelization across the full sequence during training.

### 2.1 Scaled Dot-Product & Multi-Head Attention

- **How it works:** Each token representation is linearly projected into **Query ($Q$)**, **Key ($K$)**, and **Value ($V$)** vectors. Compatibility scores are scaled by $\frac{1}{\sqrt{d_k}}$ to prevent large dot products from pushing `softmax` into tiny-gradient saturation:

  $$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V$$

  where $M$ holds $-\infty$ (`-1e9`) on masked positions (padding or future tokens). **Multi-Head Attention (MHA)** splits $d_{\text{model}}$ into $h$ parallel subspaces ($d_k = d_{\text{model}} / h$) so different heads simultaneously track syntax, coreference, and positional alignment before concatenating and projecting via $W_O$.
- **Advantages:** Direct $O(1)$ dependency path between distant tokens; full training-time parallelism; interpretable alignment weights.
- **Disadvantages:** Quadratic $O(T^2 \cdot d)$ time and memory complexity in sequence length $T$; attention matrices grow rapidly on long documents.
- **When to use:** Default backbone for translation, summarization, language modeling, multimodal fusion, and vision/audio transformers.

### 2.2 Positional Encoding

- **How it works:** Self-attention is **permutation-invariant**—shuffling tokens produces identical outputs without order information. The original Transformer adds fixed sinusoidal vectors to embeddings:

  $$PE_{(\text{pos}, 2i)} = \sin\!\left(\frac{\text{pos}}{10000^{2i/d_{\text{model}}}}\right), \qquad PE_{(\text{pos}, 2i+1)} = \cos\!\left(\frac{\text{pos}}{10000^{2i/d_{\text{model}}}}\right)$$

  Because trigonometric shifts compose linearly, relative offsets $PE_{\text{pos}+k}$ can be expressed as linear transformations of $PE_{\text{pos}}$. Modern LLMs frequently adopt learned embeddings or **RoPE (Rotary Position Embeddings)** to rotate $Q$ and $K$ directly by relative phase.
- **Advantages:** Zero learnable parameters (sinusoidal), deterministic, and smooth relative-distance geometry.
- **Disadvantages:** Extrapolation well beyond trained context lengths degrades without relative/rotary schemes (RoPE / ALiBi).
- **When to use:** Mandatory for every Transformer variant—choose sinusoidal for compact from-scratch builds and RoPE for modern decoder-only LLMs.

### 2.3 Encoder, Decoder & Masking

- **How it works:**
  - **Encoder Stack (Pre-LN):** Each layer applies bidirectional multi-head self-attention (with **padding mask**) + position-wise FFN (`Linear → GELU → Dropout → Linear`), wrapped in residual connections and `LayerNorm`.
  - **Decoder Stack:** Each layer inserts a **causal (look-ahead) mask** (lower-triangular matrix) inside self-attention so token $t$ can *only* attend to $\le t$ during teacher forcing, followed by **cross-attention** (Queries from decoder, Keys/Values from encoder memory) and FFN.
- **Advantages:** Clean modular symmetry; Pre-LN placement stabilizes gradient flow without fragile warmup sensitivity.
- **Disadvantages:** Autoregressive decoding remains sequential token-by-token at inference time (requiring **KV-caching** for fast serving).
- **When to use:** **Encoder-only** (BERT) for classification/retrieval, **Decoder-only** (GPT/Llama) for generation, and **Encoder–Decoder** (T5/classic NMT) for conditional seq2seq transformation.

### 2.4 Decoding & Modern Transformer Innovations

- **Greedy vs. Beam Search:** Greedy decoding picks $\arg\max_v P(y_t=v \mid y_{<t}, x)$ at each step (fast but myopic). **Beam search** (width $k$) tracks the top-$k$ partial sequences using length-normalized log-probabilities $\frac{1}{L^\alpha} \sum \log P(y_t)$ to avoid favoring artificially short sentences.
- **Modern LLM Advances:**
  - **FlashAttention:** IO-aware tiled GPU kernels compute exact attention in SRAM without materializing the full $T \times T$ matrix in HBM.
  - **KV-Cache:** Caches past Keys/Values across decoding steps so step $t$ costs $O(t)$ rather than recomputing the full prefix.
  - **RMSNorm, SwiGLU & Grouped-Query Attention (GQA):** Faster normalization, stronger gated FFNs, and smaller KV-cache footprints used across modern open-weight LLMs.
  - **Subword Tokenization (BPE / WordPiece / SentencePiece):** Eliminates `<unk>` OOV failures on compound words and rare morphology.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Multi30k EN-DE (31k pairs)"] --> B["EDA & Length/Freq Analysis"]
    B --> C["Pure-Python Tokenizer & Vocab"]
    C --> D["Dynamic Padding Collate + Masks"]
    D --> E["Baseline: BiGRU (No Attention)"]
    D --> F["MHA & Causal Mask Unit Checks"]
    F --> G["Transformer NMT (3 Enc + 3 Dec)"]
    G --> H["Greedy Decode"]
    G --> I["Beam Search (k=3)"]
    E --> J["BLEU, Perplexity & Attention Heatmap"]
    H --> J
    I --> J
```

## 4. Inputs & Outputs

| Submodel | Input Shape | Architecture / Key Layers | Output Shape | Loss & Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline BiGRU (no attn)** | `(B, T_s)`, `(B, T_t−1)` | 1-layer BiGRU enc → bridge → GRU dec | `(B, T_t−1, V_t)` | CE (`ignore_index=PAD`); PPL & BLEU |
| **MHA Sanity Module** | `(2, 7, 256)` | From-scratch 8-head causal self-attention | `(2, 7, 256)` + attn | Exact zero future-weight assertion |
| **Transformer NMT** | `(B, T_s)`, `(B, T_t−1)` | 3 Enc + 3 Dec Pre-LN (`d=256`, `h=8`, `ff=512`), sinusoidal PE | `(B, T_t−1, V_t)` | Label-smoothed CE (`0.1`); PPL |
| **Greedy Decoder** | `(1, T_s)` | Stepwise `argmax` rollout (`<bos>` → `<eos>`) | token list + attn map | Corpus BLEU (`sacrebleu`) |
| **Beam Decoder (`k=3`)** | `(1, T_s)` | Top-3 length-normalized log-prob search (`α=0.7`) | token list | Corpus BLEU (`sacrebleu`) |

### Key Design Choices

- **Pure-Python regex tokenizer + `Vocab` (instead of `torchtext`):** Avoids brittle deprecated binary dependencies on Python 3.12 while staying fully transparent and inspectable.
- **Noam warmup LR schedule + AdamW (`β=(0.9, 0.98), ε=1e-9`):** Prevents early attention-score instability during initial random projections before decaying smoothly as $step^{-0.5}$.
- **Label smoothing (`0.1`) during training, standard CE during eval:** Discourages overconfident token logits (improving BLEU and calibration) while keeping validation perplexity strictly comparable across models.
- **Pre-LayerNorm residual blocks:** Stabilizes gradient propagation in deep from-scratch Transformer stacks without requiring delicate tuning.
- **Built-in unit assertions on `MultiHeadAttention`:** Confirms causal mask sets all upper-triangular attention weights exactly to zero before wasting GPU epochs.

## 5. Complexity & Model Assumptions

- **Per-Layer Complexity (vs. RNN):** Self-attention costs **$O(T^2 \cdot d)$** FLOPs and **$O(T^2)$** attention-map memory with **$O(1)$** sequential path length, vs. RNN's $O(T \cdot d^2)$ compute and $O(T)$ sequential depth.
- **Parameter Count:** For `d_model=256`, `h=8`, `L=3`, `d_ff=512`, parameters are roughly **~7–9M** (embedding + output head + 3 encoder + 3 decoder layers), comfortably fitting in single-GPU VRAM and exporting `<40 MB`.
- **Inductive Biases:** Minimal structural bias—relies on positional encoding and data scale rather than hard locality or recurrence, making Transformers excel when data scales but slightly more prone to overfitting on tiny datasets without dropout and label smoothing.
- **Convergence Notes:** Transformer typically trails or matches BiGRU in epoch 1–2 while attention warms up, then decisively overtakes it on reordering and long captions.

## 6. Experimental Results & Diagnostic Visualizations

Executed locally on **NVIDIA GeForce GTX 1650 (CUDA 12.1)** with `FAST_MODE = True` (`EPOCHS = 10`, `BATCH_SIZE = 128`, `D_MODEL = 256`, `N_HEADS = 8`, `NUM_LAYERS = 3`, `D_FF = 512`, `SEED = 42`). Causal mask and attention shape unit assertions passed before training, and `detokenize()` restored clean punctuation prior to `sacrebleu` scoring (`n_eval_bleu = 200`).

| Model / Decoding | Val Perplexity | Test Corpus BLEU | Notes |
| :--- | :---: | :---: | :--- |
| `bigru_no_attn` (greedy) | 19.545 | 6.40 | Fixed-vector bottleneck baseline (no attention) |
| `transformer_greedy` | **7.821** | 18.33 | From-scratch Pre-LN Transformer (`argmax`) |
| **`transformer_beam3`** | **7.821** | **22.73** | Length-normalized beam search (`k=3`, `α=0.7`) |

**Sample Test Translation (`transformer_beam3`):**
- `EN:` *"A man in an orange hat starring at something."*
- `REF:` *"Ein Mann mit einem orangefarbenen Hut, der etwas anstarrt."*
- `TX:` *"ein mann mit einem orangefarbenen hut starrt auf etwas an."*

### Why Did X Happen?

- **Why did the Transformer cut validation perplexity by more than half (`19.545 → 7.821`) and nearly triple greedy BLEU (`6.40 → 18.33`)?** Without attention, `BiGRU` must squeeze the entire English sentence into one fixed vector before generating a single German word—losing nouns and reordering cues on longer captions. Cross-attention lets the decoder query the exact relevant source tokens at every output step.
- **Why did `beam=3` jump another `+4.40` BLEU (`18.33 → 22.73`) at the same perplexity?** Greedy `argmax` commits irrevocably to locally likely words (causing drift on verb-final German clauses), while length-normalized beam search keeps multiple hypotheses alive until the full clause resolves.
- **Why did *"A girl in karate uniform breaking a stick..."* repeat *"stock"* in the sample output?** Classic **exposure bias** and word-level `<unk>` scarcity (`MIN_FREQ = 2`) over a 10-epoch run—subword BPE tokenization, longer training (`FAST_MODE = False`), or mild repetition penalty eliminates this loop.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| EN vs. DE length histogram | Pick `MAX_LEN` without excessive truncation or padding | Confirm 95th percentile fits well below `MAX_LEN=40` | Almost all captions span 6–25 tokens, fitting cleanly under `MAX_LEN=40` with minimal truncation |
| EN vs. DE length scatter | Check alignment proportionality between languages | Tight diagonal spread confirms clean parallel captions | Tight positive correlation along the `y = x` diagonal confirms clean parallel pairs |
| Top 15 EN token bar chart | Inspect Zipfian frequency & stopword dominance | Guides `MIN_FREQ=2` cutoff to balance vocab vs. `<unk>` | Visual-caption staples (`a`, `.`, `in`, `the`, `man`, `woman`, `two`) dominate the corpus |
| Validation perplexity curves | Track token-level cross-entropy improvement | Lower PPL = sharper next-token distribution | Transformer drops steeply to `15.9` by Epoch 2 and finishes at `7.82` vs. BiGRU plateauing near `19.55` |
| Corpus BLEU bar chart | Compare end-to-end translation quality directly | Higher BLEU reflects stronger n-gram overlap & reordering | Massive step-ups: `6.4` (BiGRU) → `18.3` (Transformer greedy) → `22.7` (Transformer beam=3) |
| Cross-attention heatmap | Verify learned token-to-token alignment | Bright near-diagonal / reordered blocks prove true cross-attention | Crisp semantic locks: `mann → man`, `orangefarbenen → orange`, `hut → hat` (bright yellow peak), `etwas → something` |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs & Trade-Offs:**
  - *Warmup Steps:* Too short causes early divergence; too long wastes epochs in low-LR drift.
  - *Label Smoothing (`0.1`):* Slightly raises train/val cross-entropy while improving generalization and BLEU.
  - *Beam Width (`3–5`) & Length Penalty (`α=0.6–0.8`):* Higher beams improve translation quality at linear latency cost; beyond ~5–8 gains plateau or degrade.
  - *Word vs. Subword Vocab:* Word-level `MIN_FREQ=2` leaves `<unk>` tokens on unseen German compounds.
- **Production Next Steps:** Upgrade to **BPE / SentencePiece subword tokenization**, add **KV-caching** for fast autoregressive inference, train with **bf16/fp16 AMP** + `torch.compile`, and benchmark against pretrained `MarianMT` / `T5` / `mBART`.

## 8. Interview / Viva Q&A

### Project-Specific Questions

**Q1: Why scale by $\frac{1}{\sqrt{d_k}}$ inside dot-product attention?**
If $q, k$ have zero mean and unit variance, $q \cdot k$ has variance $d_k$. Without dividing by $\sqrt{d_k}$, large dot products push `softmax` into saturated regions with near-zero gradients.

**Q2: Why did we use label smoothing only during training and plain Cross-Entropy for validation?**
Label smoothing intentionally raises the theoretical loss floor by redistributing mass (`0.1`) off the true token; evaluating both BiGRU and Transformer with unsmoothed CE ensures apples-to-apples perplexity comparison.

### General Topic Interview Questions

**Q3: Why did Transformers replace RNNs/LSTMs for NLP?**
RNNs process tokens sequentially (blocking GPU parallelism) and compress history through a finite hidden state. Transformers process all tokens in parallel during training and link any two positions directly in $O(1)$ path length.

**Q4: Why is Positional Encoding required in a Transformer?**
Self-attention treats its input as an unordered set (permutation equivariance/invariance). Positional encodings inject absolute or relative ordering so the model distinguishes `"dog bites man"` from `"man bites dog"`.

**Q5: Explain the difference between Encoder self-attention, Decoder causal self-attention, and Cross-attention.**
Encoder self-attention sees all non-pad source tokens bidirectionally. Decoder self-attention adds a causal upper-triangular mask so step $t$ cannot peek at future target tokens. Cross-attention pulls Queries from the decoder and Keys/Values from the encoder output.

**Q6: How do modern LLMs handle quadratic $O(T^2)$ attention cost at inference?**
Training uses **FlashAttention** (exact tiled SRAM computation), while autoregressive decoding stores past Keys/Values in a **KV-cache** and shares K/V heads via **Grouped-Query Attention (GQA)**.

**Q7: Pre-LN vs. Post-LN Transformers — what is the practical difference?**
Original Post-LN places `LayerNorm` *after* the residual add, making deep stacks sensitive to warmup and gradient spikes. Pre-LN normalizes *before* each sublayer, creating a cleaner identity gradient path and much more stable training.

**Q8: What is a KV-cache, and why is it essential for autoregressive LLM inference?**
Without caching, generating token $t$ recomputes Keys and Values for all previous tokens (`O(N²)` per step). Storing past `K` and `V` tensors reduces history attention to `O(1)` recompute per generated token—at the cost of VRAM.

**Q9: How do MQA and GQA shrink the KV-cache memory bottleneck?**
**Multi-Query Attention (MQA)** shares a single `K/V` head across all query heads; **Grouped-Query Attention (GQA)** shares one `K/V` pair per group of query heads, cutting KV memory bandwidth dramatically with minimal quality loss.

**Q10: How does RoPE (Rotary Position Embedding) differ from absolute positional encoding?**
Instead of adding fixed vectors to embeddings, **RoPE** rotates `Q` and `K` pairs in 2D by angles proportional to token index—so their dot product depends naturally on **relative distance** $(m - n)$ and extrapolates better to longer contexts.

**Q11: Is FlashAttention an approximation, or exact attention?**
**Exact.** FlashAttention produces the exact same mathematical output as standard softmax attention, avoiding `O(N²)` HBM memory traffic via IO-aware GPU SRAM tiling and online softmax recomputation.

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
      <td rowspan="3">Attention Mechanisms</td>
      <td>Bahdanau / Luong</td>
      <td>Classic additive / multiplicative alignment over RNN encoder hidden states.</td>
    </tr>
    <tr>
      <td>Scaled Dot-Product</td>
      <td>softmax(<i>QK</i><sup>&top;</sup> / &radic;<i>d<sub>k</sub></i> + <i>M</i>) <i>V</i>; prevents softmax saturation.</td>
    </tr>
    <tr>
      <td>Multi-Head / Visual</td>
      <td>Parallel subspaces track syntax &amp; alignment; visual attention queries image regions.</td>
    </tr>
    <tr>
      <td rowspan="2">Positional Schemes</td>
      <td>Sinusoidal PE</td>
      <td>Fixed multi-frequency sin/cos waves encoding relative offsets linearly.</td>
    </tr>
    <tr>
      <td>Learned / RoPE</td>
      <td>Trainable position vectors or rotary complex-plane rotations on <i>Q</i>, <i>K</i>.</td>
    </tr>
    <tr>
      <td rowspan="3">Masking</td>
      <td>Padding Mask</td>
      <td>Prevents attention from weighting <code>&lt;pad&gt;</code> tokens in variable-length batches.</td>
    </tr>
    <tr>
      <td>Causal Look-Ahead Mask</td>
      <td>Upper-triangular &minus;&infin; mask enforcing autoregressive left-to-right decoding.</td>
    </tr>
    <tr>
      <td>Cross-Attention</td>
      <td>Decoder queries attend over bidirectional encoder memory (<i>K</i>, <i>V</i>).</td>
    </tr>
    <tr>
      <td rowspan="3">Transformer Families</td>
      <td>Encoder-Only (BERT)</td>
      <td>Bidirectional context for classification, tagging, and embeddings.</td>
    </tr>
    <tr>
      <td>Decoder-Only (GPT / Llama)</td>
      <td>Causal next-token generation scaling cleanly to frontier LLMs.</td>
    </tr>
    <tr>
      <td>Encoder&ndash;Decoder (T5)</td>
      <td>Conditional sequence transformation (translation, summarization).</td>
    </tr>
    <tr>
      <td rowspan="3">Decoding &amp; Efficiency</td>
      <td>Greedy / Beam Search</td>
      <td>Argmax step selection vs. length-normalized top-<i>k</i> hypothesis tracking.</td>
    </tr>
    <tr>
      <td>Label Smoothing / Warmup</td>
      <td>Prevents overconfident logits and stabilizes early attention gradients.</td>
    </tr>
    <tr>
      <td>KV-Cache / FlashAttention</td>
      <td>Caches prefix <i>K</i>, <i>V</i> for fast decoding; IO-aware tiled GPU exact attention.</td>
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
Loads directly from Hugging Face `bentrevett/multi30k` (no Kaggle key or `torchtext` needed). In Google Colab, Step 2 installs dependencies and enables CUDA automatically.

### PyTorch ↔ TensorFlow/Keras Quick Reference

| Keras / TensorFlow | PyTorch |
| :--- | :--- |
| `layers.MultiHeadAttention` | Custom `MultiHeadAttention` (or `nn.MultiheadAttention`) |
| `layers.LayerNormalization` | `nn.LayerNorm` |
| `tf.linalg.band_part` causal mask | `torch.tril(torch.ones(T, T)).bool()` |
| `LearningRateSchedule` | `torch.optim.lr_scheduler.LambdaLR` (Noam) |

### Runtime Outputs

- `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, `models/best_transformer.pt`
