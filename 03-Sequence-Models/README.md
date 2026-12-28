# 03 — Sequence Models: Multivariate Weather Forecasting (RNN, LSTM, GRU)

An end-to-end PyTorch time-series forecasting benchmark comparing **Persistence & Linear Lag Baselines → Vanilla RNN → Stacked LSTM → Stacked GRU → Direct Multi-Step Conv1D–BiGRU**, complete with **BPTT gradient-norm diagnostics** and cyclical meteorological feature engineering.
Trained on the **Jena Climate 2009–2016** dataset (**420,551 rows × 15 columns** at 10-minute intervals, resampled hourly to ~70,091 timesteps) using strictly chronological splits to eliminate future leakage.
**Headline Result:** **2.1881°C Test MAE** (`vanilla_rnn` at `t+24h`, beating persistence `2.5081°C` and linear `2.3560°C`; `gru_stacked` `2.1951°C`, `lstm_stacked` `2.2126°C`) and **1.7539°C average MAE** across the full **24-hour multi-step horizon** (`conv_bigru_24h`, rising from `~0.81°C` at `t+1h` to `~2.22°C` at `t+24h`).

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Name & Source** | Jena Climate 2009–2016 — Kaggle CLI `mnassrib/jena-climate` |
| **Scale & Modality** | **420,551 rows × 15 columns** (timestamp + 14 meteorological sensors at 10-min intervals; resampled to **hourly** steps → ~70,091 rows) |
| **Target & Horizon** | Continuous air temperature `T (degC)` at **t + 24 h** (single-step) and **t + 1 … 24 h** (direct multi-step forecast) from a **72-hour** lookback window |
| **Key Challenges** | Known `-9999` sentinel anomalies in wind speed, circular periodicity of wind direction & calendar time (requiring sin/cos encoding), strong diurnal/seasonal cycles, and long-horizon memory decay under plain recurrence |

## 2. Theoretical Foundations

### 2.0 Overview

Sequence models process ordered data $x_1, x_2, \dots, x_T$ where order encodes causal or temporal structure. Recurrent networks maintain a fixed-size hidden memory state $h_t = f_\theta(h_{t-1}, x_t)$ updated with shared weights across every timestep, handling variable lengths naturally. Depending on task structure, recurrent models operate as **sequence-to-vector** (forecasting/sentiment), **vector-to-sequence** (captioning), **sequence-to-sequence** (frame labeling), or **encoder–decoder** (translation/multi-step forecasting). Training unrolls the network over time via **Backpropagation Through Time (BPTT)**.

### 2.1 Vanilla RNN & Unstable Gradients

- **How it works:** A simple recurrent layer computes:

  $$h_t = \tanh(W_{xh} x_t + W_{hh} h_{t-1} + b)$$

  Backpropagating across $k$ steps multiplies gradients repeatedly by $W_{hh}^\top \mathrm{diag}(1 - h_t^2)$. If the spectral radius of $W_{hh}$ is $<1$, gradients shrink exponentially (**vanishing gradients**), causing short-term memory loss; if $>1$, they grow exponentially (**exploding gradients**), producing NaNs.
- **Advantages:** Minimal parameter count and straightforward intuition for temporal recurrence.
- **Disadvantages:** Struggles to capture dependencies beyond ~10–20 steps; strictly sequential training prevents cross-time parallelization.
- **When to use:** Short-context diagnostic baselines and illustrating BPTT instability against gated memory cells.

### 2.2 LSTM (Long Short-Term Memory)

- **How it works:** LSTM separates short-term hidden state $h_t$ from a dedicated **cell state $c_t$** acting as an additive conveyor belt (Constant Error Carousel):

  $$f_t = \sigma(W_f [h_{t-1}, x_t] + b_f), \quad i_t = \sigma(W_i [h_{t-1}, x_t] + b_i), \quad o_t = \sigma(W_o [h_{t-1}, x_t] + b_o)$$

  $$\tilde{c}_t = \tanh(W_c [h_{t-1}, x_t] + b_c), \quad c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \quad h_t = o_t \odot \tanh(c_t)$$

  The **forget gate ($f_t$)**, **input gate ($i_t$)**, and **output gate ($o_t$)** let gradients flow cleanly along $c_t$ without repeated squashing matrix multiplies.
- **Advantages:** Robust long-range memory retention across dozens to hundreds of steps; fine-grained control over writing, keeping, and exposing state.
- **Disadvantages:** ~4× the parameters of a vanilla RNN; slower per step than GRU or Conv1D; still sequential across time.
- **When to use:** Complex, noisy, long-horizon time series or speech/sensor streams where separate memory control pays off.

### 2.3 GRU (Gated Recurrent Unit)

- **How it works:** GRU merges $c_t$ and $h_t$ into a single state controlled by two gates — **reset ($r_t$)** and **update ($z_t$)**:

  $$z_t = \sigma(W_z [h_{t-1}, x_t]), \quad r_t = \sigma(W_r [h_{t-1}, x_t])$$

  $$\tilde{h}_t = \tanh(W [r_t \odot h_{t-1}, x_t]), \quad h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$$

  When $z_t \approx 0$, the previous hidden state copies forward untouched.
- **Advantages:** ~25% fewer parameters and faster wall-clock training than LSTM while frequently matching its accuracy on medium-sized datasets.
- **Disadvantages:** Slightly less expressive memory decoupling than LSTM on very long, multi-scale symbolic sequences.
- **When to use:** Default gated recurrent architecture for forecasting and streaming sequence baselines.

### 2.4 Deep RNNs, Conv1D / WaveNet & Sequence NLP Concepts

- **Deep Stacked & Multi-Step Forecasting:** Stacking recurrent layers extracts hierarchical temporal features (hourly noise → diurnal patterns → multi-day fronts). **Direct multi-step forecasting** predicts all $H$ future steps simultaneously, avoiding error accumulation suffered by **recursive (autoregressive)** rollout.
- **1D Convolutions & WaveNet Intuition:** Strided or **causal dilated Conv1D** layers expand temporal receptive fields exponentially in parallel across GPU cores—making `Conv1D` stems ideal front-ends for denoising high-frequency sensor series before BiGRU encoding.
- **Stateful vs. Stateless RNNs & Char-RNN:** Stateless training resets $h_0=0$ each batch; **stateful** training carries hidden state across contiguous window chunks (e.g., character-level language modeling / **Char-RNN** text generation).
- **Padding, Masking, Embeddings, BiRNN & Beam Search:** Variable-length text requires padding masks (`pack_padded_sequence`) so pad tokens never pollute states; **pretrained embeddings** transfer lexical geometry; **Bidirectional RNNs** fuse past and future context (valid only when the whole sequence is available, e.g., encoder stems or sentiment analysis); **beam search** retains top-$k$ hypotheses during encoder–decoder decoding.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Jena Climate (420k, 10-min)"] --> B["Hourly Resample & Sentinel Clean"]
    B --> C["Wind Vectors & Sin/Cos Time"]
    C --> D["Chronological Split (70/15/15)"]
    D --> E["StandardScaler + 72h Windows"]
    E --> F["Persistence & Linear Baselines"]
    E --> G["Vanilla RNN (BPTT Diagnostics)"]
    E --> H["Stacked LSTM + LayerNorm"]
    E --> I["Stacked GRU + LayerNorm"]
    E --> J["Conv1D-BiGRU (24h Direct)"]
    F --> K["Eval (°C), Curves & Export"]
    G --> K
    H --> K
    I --> K
    J --> K
```

## 4. Inputs & Outputs

| Submodel | Input Shape | Architecture / Key Layers | Output Shape | Loss & Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline Persistence** | `(B, 72, F)` | Identity rule $\hat{T}_{t+24} = T_t$ | `(B, 1)` °C | MAE & RMSE (°C) |
| **Baseline Linear Lag** | `(B, 72, F)` | Flattened `nn.Linear(72·F, 1)` | `(B, 1)` scaled | MSE; MAE & RMSE (°C) |
| **Vanilla RNN** | `(B, 72, F)` | 2-layer `nn.RNN(tanh, h=64)` + Dropout + head | `(B, 1)` scaled | MSE; MAE, RMSE & grad norm |
| **Stacked LSTM** | `(B, 72, F)` | 2-layer `nn.LSTM(h=64)` + `LayerNorm` + head | `(B, 1)` scaled | MSE; MAE, RMSE & grad norm |
| **Stacked GRU** | `(B, 72, F)` | 2-layer `nn.GRU(h=64)` + `LayerNorm` + head | `(B, 1)` scaled | MSE; MAE, RMSE & grad norm |
| **Conv1D–BiGRU (24h)** | `(B, 72, F)` | 2× `Conv1d(32, k=3)` + 2-layer BiGRU + `LayerNorm` + linear `24` | `(B, 24)` scaled | MSE; multi-step MAE/RMSE (°C) |

### Key Design Choices

- **Strictly chronological 70/15/15 split:** Random shuffling leaks adjacent overlapping weather hours into both train and test, yielding wildly optimistic errors.
- **Cyclical `(Wx, Wy)` wind vectors & `sin/cos` time encodings:** Avoids artificial discontinuities between `359°` and `0°` (or `23:59` and `00:00`) and eliminates `-9999` sentinel artifacts.
- **Naive persistence baseline first:** Establishes the minimum bar any neural forecaster must decisively beat; weather exhibits strong autocorrelation.
- **`LayerNorm` + gradient clipping (`max_norm=1.0`):** Stabilizes BPTT updates without mini-batch statistics shifting across temporal regimes.
- **Direct 24-hour multi-step head:** Avoids compounding recursive rollout drift when forecasting a full day ahead.

## 5. Complexity & Model Assumptions

- **Time & Memory Complexity:** Recurrent layers cost $O(B \cdot T \cdot H^2)$ FLOPs sequentially along $T=72$ steps (non-parallelizable across time), whereas `Conv1d` computes all $T$ steps in parallel at $O(B \cdot T \cdot C^2 \cdot k)$.
- **Relative Gate Cost:** For hidden size $H$, parameter count scales as roughly `1×` (Vanilla RNN), `3×` (GRU), and `4×` (LSTM) per layer.
- **Inductive Biases:** Assumes Markovian transition structure summarized by a fixed-width hidden state and approximate stationarity of physical sensor dynamics across seasons (though climate drift violates exact stationarity).
- **Convergence Notes:** Pre-clip gradient-norm logs reveal exploding spikes or vanishing shrinkage in deep unrolled windows; AdamW + Cosine Annealing smoothly lowers MSE in °C.

## 6. Experimental Results & Diagnostic Visualizations

Executed locally on **NVIDIA GeForce GTX 1650 (CUDA 12.1)** with `FAST_MODE = True` (hourly resampling: `~70,091` rows, chronological `70/15/15` split, `LOOKBACK = 72 h`, `HORIZON = 24 h`, `EPOCHS = 8`, `BATCH_SIZE = 256`, `SEED = 42`).

| Model | Horizon | Test MAE (°C) | Test RMSE (°C) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `baseline_persistence` | `t+24h` | 2.5081 | 3.2596 | Naive $\hat{T}_{t+24}=T_t$ |
| `baseline_linear` | `t+24h` | 2.3560 | 2.9956 | Linear AR lag regression |
| **`vanilla_rnn`** | `t+24h` | **2.1881** | **2.7904** | Plain tanh recurrence (best `t+24h` single-step) |
| `gru_stacked` | `t+24h` | 2.1951 | 2.7969 | 2-layer GRU + LayerNorm |
| `lstm_stacked` | `t+24h` | 2.2126 | 2.8236 | 2-layer LSTM + LayerNorm |
| `conv_bigru_24h` | `t+1…24h` avg | 1.7539 | 2.3013 | Direct multi-step (`~0.81°C` at `1h` → `~2.22°C` at `24h`) |

### Why Did X Happen?

- **Why does `conv_bigru_24h` show `1.7539°C` while the other rows sit near `2.2°C`?** That is an important horizon-definition nuance: `conv_bigru_24h` averages error across all **24 horizons (`t+1h` to `t+24h`)**, where short-range `1–6h` predictions (`~0.8–1.5°C` MAE) pull the average down. At the **exact `t+24h` mark** (bottom-right curve), `conv_bigru_24h` reaches **`~2.22°C` MAE**—matching the single-step `RNN/GRU/LSTM` cluster!
- **Why did `vanilla_rnn` slightly tie/edge `LSTM` and `GRU` on this 72-hour weather run (`2.1881°C` vs. `2.1951°C` / `2.2126°C`)?** With hourly resampling, `T+24h` is dominated by the strong diurnal cycle and recent 1–2 day thermodynamics, so `72` steps with `LayerNorm`/clipping and only 8 epochs doesn't bottleneck `vanilla_rnn` severely; `LSTM` and `GRU` have 3–4× more parameters and typically separate more cleanly on longer sequences (`168h+`), noisier raw 10-minute windows, or longer training (`FAST_MODE = False`).
- **Why did all recurrent models clearly beat `baseline_persistence` (`2.51°C`) and `baseline_linear` (`2.36°C`)?** Non-linear interactions between pressure drops, humidity, wind vectors, and solar phase let recurrent states anticipate cold fronts rather than echoing yesterday's temperature.
- **Why are `lstm_stacked` and `gru_stacked` gradient norms larger and smoother than `vanilla_rnn`?** In the BPTT diagnostic panel, gated cells sustain stronger early gradients (`0.93` / `1.21` vs. `0.66` at Epoch 0) and decay smoothly toward `0.38–0.40`, whereas `vanilla_rnn` stays flatter and lower (`0.29–0.48`)—the signature of squashed Jacobian flow across 72 steps.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| Multi-year temperature series | Confirm seasonality and absence of missing gaps | Smooth repeating annual waves validate resampling integrity | Clean 8-year seasonal sine wave (`-22°C` winters to `+37°C` summers) with no gaps |
| 14-day zoomed diurnal cycle | Verify 24h oscillation justifying `LOOKBACK=72h` | Clear daily peaks/troughs motivate cyclical `sin/cos` time features | Strong daily oscillation plus multi-day cold snaps (`-23°C` around Jan 7, 2009) |
| Wind velocity histogram | Catch known `-9999` sentinel anomalies before training | Extreme negative tails require clamping/masking | Right-skewed `0–10 m/s` main mass; sentinel outliers cleanly handled before vector encoding |
| Sensor correlation heatmap | Understand redundant thermodynamic variables | Strong blocks (`T`, `Tpot`, `Tdew`, `VPmax`) explain linear-baseline strength | Temperature & vapor-pressure features strongly correlate; air density `rho` is strongly anti-correlated |
| Val MAE & BPTT gradient norms | Track convergence and gradient health across RNN/LSTM/GRU | Flat/shrinking norms indicate vanishing; spikes indicate clipping events | All gated/recurrent models beat persistence (`2.51°C`) by Epoch 1; LSTM/GRU maintain healthier gradient norms than vanilla RNN |
| 10-day forecast overlay & horizon MAE | Inspect phase lag and multi-step error growth | Closer peak alignment = lower MAE; rising curve reflects forecast uncertainty | Captures diurnal timing accurately with slight amplitude damping; direct multi-step MAE rises smoothly `~0.81°C` (`1h`) → `~2.22°C` (`24h`) |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs & Trade-Offs:**
  - *Lookback (`72h` vs. `168h`):* Longer windows capture weekly/synoptic fronts but increase BPTT latency and vanishing-gradient exposure.
  - *Resampling Stride (`6` = hourly vs. `1` = 10-min):* Finer resolution preserves rapid pressure drops at 6× longer sequences.
  - *Hidden Size (`64–128`) & Layers (`1–3`):* Excess capacity quickly memorizes seasonal weather anomalies on a single station.
- **Limitations & Production Notes:** Single weather station (Jena, Germany) limits spatial generalization; deterministic MSE ignores predictive uncertainty (add quantile/pinball loss for confidence bands). Production pipelines should monitor covariate drift (climate trends, sensor outages) and consider Temporal Fusion Transformers or PatchTST for longer horizons.

## 8. Interview / Viva Q&A

### Project-Specific Questions

**Q1: Why is `baseline_persistence` mandatory before training an LSTM on weather data?**
Because temperature changes smoothly, predicting `T[t+24h] = T[t]` already captures diurnal phase alignment. Without that baseline, a mediocre neural model can look artificially impressive on `R²`.

**Q2: Why did we replace `wd (deg)` with `(Wx, Wy)` wind vectors?**
Wind direction `359°` and `1°` are physically nearly identical but numerically far apart; multiplying by wind speed projects direction smoothly onto Cartesian axes and naturally weights calm winds near zero.

### General Topic Interview Questions

**Q3: Why do vanilla RNNs suffer from vanishing and exploding gradients during BPTT?**
Repeated multiplication of the shared recurrent matrix $W_{hh}$ across $T$ steps causes eigenvalues $<1$ to decay exponentially to zero (vanishing memory) and eigenvalues $>1$ to blow up exponentially (exploding updates).

**Q4: How does an LSTM solve vanishing gradients mathematically?**
Its cell state $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$ propagates gradients *additively* through the forget gate rather than through repeated `tanh` matrix products, acting as a gated gradient highway.

**Q5: LSTM vs. GRU — when would you choose one over the other?**
GRU merges cell and hidden state with two gates (reset, update) instead of three, giving fewer parameters and faster training—often equal to LSTM on moderate datasets. LSTM is preferred when complex, very long-horizon sequences benefit from decoupled read/write memory control.

**Q6: Why use a Bidirectional RNN only on the encoder (or offline classification) and not for causal forecasting?**
A BiRNN reads future timesteps backward; using it directly inside a live forecasting decoder leaks future targets that won't exist at inference time.

**Q7: What is the difference between stateful and stateless RNNs?**
Stateless RNNs reset the hidden state to zero after every mini-batch. Stateful RNNs carry hidden states forward across ordered contiguous chunks to model dependencies longer than a single truncated window.

**Q8: Why couldn't RNNs and LSTMs scale to frontier LLM sizes on modern GPUs?**
Each hidden state $h_t$ strictly depends on $h_{t-1}$, forcing sequential execution across $T$ timesteps and preventing GPUs from parallelizing across the sequence dimension during training.

**Q9: What is Truncated BPTT, and why is it used?**
Unrolling over thousands of timesteps explodes memory and destabilizes gradients. Truncated BPTT splits long streams into fixed chunks of length $k$, backpropagating only $k$ steps while optionally carrying the detached hidden state forward.

**Q10: What fixes exploding gradients vs. vanishing gradients in recurrent models?**
**Gradient clipping** (`clip_grad_norm_`) caps extreme update norms to cure *exploding* gradients, while **gating mechanisms** (LSTM/GRU) and `LayerNorm` preserve additive error paths to mitigate *vanishing* gradients.

**Q11: Why is `pack_padded_sequence` (or masking) critical for variable-length sequences?**
Without masking, `<pad>` tokens advance hidden states and distort gradients/loss averages—causing short sequences to decay differently than long ones.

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
      <td rowspan="3">Sequence Tasks</td>
      <td>Seq-to-Vector</td>
      <td>Reads full history window to predict a single future scalar or class.</td>
    </tr>
    <tr>
      <td>Seq-to-Seq (Aligned)</td>
      <td>Outputs a prediction at every timestep (e.g., frame labeling, tagging).</td>
    </tr>
    <tr>
      <td>Encoder&ndash;Decoder</td>
      <td>Encodes variable input into context for a separate autoregressive decoder.</td>
    </tr>
    <tr>
      <td rowspan="4">Recurrent Cells</td>
      <td>Vanilla RNN</td>
      <td>Single tanh update <i>h<sub>t</sub></i> = tanh(<i>W<sub>xh</sub>x<sub>t</sub></i> + <i>W<sub>hh</sub>h<sub>t&minus;1</sub></i>); short memory.</td>
    </tr>
    <tr>
      <td>LSTM</td>
      <td>Separate cell state <i>c<sub>t</sub></i> with forget, input &amp; output gates preserving long gradients.</td>
    </tr>
    <tr>
      <td>GRU</td>
      <td>Simpler 2-gate cell (reset, update) merging <i>c<sub>t</sub></i> and <i>h<sub>t</sub></i>; faster with fewer params.</td>
    </tr>
    <tr>
      <td>Bidirectional RNN</td>
      <td>Concatenates forward and backward passes to access full left/right context.</td>
    </tr>
    <tr>
      <td rowspan="3">Training &amp; Stability</td>
      <td>BPTT / Truncated BPTT</td>
      <td>Unrolls recurrence across time for backprop; truncation caps memory cost.</td>
    </tr>
    <tr>
      <td>Gradient Clipping</td>
      <td>Caps &ell;<sub>2</sub> norm of gradients before step to prevent exploding updates.</td>
    </tr>
    <tr>
      <td>LayerNorm / Stateful Mode</td>
      <td>Per-step normalization stabilizes states; stateful mode carries <i>h</i> across batches.</td>
    </tr>
    <tr>
      <td rowspan="2">Forecasting Strategies</td>
      <td>Direct Multi-Step</td>
      <td>Predicts entire horizon vector [<i>t</i>+1, &hellip;, <i>t</i>+<i>H</i>] in one forward pass.</td>
    </tr>
    <tr>
      <td>Recursive Rollout</td>
      <td>Feeds one-step predictions back as inputs; prone to compounding error drift.</td>
    </tr>
    <tr>
      <td rowspan="3">Related NLP &amp; Conv</td>
      <td>Conv1D / WaveNet</td>
      <td>Causal dilated 1D convolutions grow receptive field exponentially in parallel.</td>
    </tr>
    <tr>
      <td>Masking / Embeddings</td>
      <td>Ignores pad tokens via length masks; pretrained embeddings seed word semantics.</td>
    </tr>
    <tr>
      <td>Char-RNN / Beam Search</td>
      <td>Character-level generation; beam search tracks top-<i>k</i> candidate output sequences.</td>
    </tr>
  </tbody>
</table>

## 10. Setup & Execution

### Folder Layout (Strictly Notebook-Only)

- `.gitignore`, `requirements.txt`, `README.md`, `walkthrough.ipynb`

### Quickstart

Provide Kaggle credentials via `KAGGLE_API_TOKEN`, `~/.kaggle/access_token`, or `~/.kaggle/kaggle.json` (Colab Step 2 prompts upload automatically).

```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```

### PyTorch ↔ TensorFlow/Keras Quick Reference

| Keras / TensorFlow | PyTorch |
| :--- | :--- |
| `SimpleRNN` / `LSTM` / `GRU` | `nn.RNN` / `nn.LSTM` / `nn.GRU(batch_first=True)` |
| `Bidirectional(GRU(h))` | `nn.GRU(..., bidirectional=True)` |
| `Masking(mask_value=0)` | `pack_padded_sequence` / attention padding masks |
| `tf.data.Dataset.window()` | Custom sliding-window `Dataset` |
| Causal `Conv1D` | Left-padded `nn.Conv1d` |

### Runtime Outputs

- `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, `models/best_seq.pt`
