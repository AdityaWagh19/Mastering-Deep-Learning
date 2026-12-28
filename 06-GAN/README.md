# 06 — GANs: Landscape Synthesis & Unpaired Monet Transfer (GAN, DCGAN, CycleGAN)

An end-to-end PyTorch generative adversarial modeling project progressing from a **Basic MLP-GAN baseline → DCGAN (`64×64` landscape synthesis) → CycleGAN (unpaired Photo ↔ Monet style transfer with PatchGAN, cycle-consistency & identity losses)**.
Powered by **Monet2Photo** (**1,193 Monet paintings & 7,038 natural landscape photos**, 8,231 total images) fetched cleanly from the UC Berkeley CycleGAN mirror with automatic Hugging Face `huggan/monet2photo` fallback.
**Headline Result:** **Cycle-Consistency L1 improved `0.616 → 0.4915`** in 3 `FAST_MODE` epochs (`id_L1 = 0.2345`, `loss_D = 0.4122`); `DCGAN` already forms sky/horizon layouts vs. noisy `MLP-GAN` squares while illustrating classic discriminator-overpowering (`loss_G = 5.4842`, `loss_D = 0.3689`).

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Name & Source** | Monet2Photo — UC Berkeley CycleGAN archive / Hugging Face `huggan/monet2photo` fallback |
| **Scale & Modality** | **8,231 RGB images** split into two **unpaired** domains: Domain A = **1,193 Monet paintings** (`trainA`/`testA`), Domain B = **7,038 landscape photos** (`trainB`/`testB`) |
| **Target & Task** | Unconditional generation `z → Photo` (MLP-GAN, DCGAN) + unpaired domain translation `Photo ↔ Monet` (CycleGAN) |
| **Key Challenges** | Classic GAN instability (oscillation, mode collapse), strong domain asymmetry (nearly 6× more photos than Monet paintings), lack of paired ground truth for style transfer, and painterly texture fidelity at low epoch budgets |

## 2. Theoretical Foundations

### 2.0 Overview

Generative Adversarial Networks frame distribution learning as a **two-player zero-sum minimax game** between a **Generator $G$** (mapping noise $z \sim p_z$ or source domain $x$ to synthetic samples) and a **Discriminator $D$** (distinguishing real data from fakes):

$$\min_G \max_D \; V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}[\log D(x)] + \mathbb{E}_{z \sim p_z}[\log(1 - D(G(z)))]$$

At global optimality, $D^*(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}$ and the generator implicitly minimizes the **Jensen–Shannon (JS) divergence** between $p_g$ and $p_{\text{data}}$—without ever needing an explicit pixel-wise reconstruction loss.

### 2.1 Training Difficulties, Mode Collapse & WGAN

- **How it works:** Unlike convex/single-objective optimization, alternating gradient updates seek a **Nash equilibrium** rather than a simple minimum.
  - **Vanishing Gradients:** If $D$ overpowers $G$ early, $D(G(z)) \to 0$ and $\log(1 - D(G(z)))$ saturates. Practical GANs train $G$ with the **non-saturating objective** (maximizing $\log D(G(z))$ or LSGAN MSE) and use one-sided label smoothing (`0.9` for real targets).
  - **Mode Collapse:** $G$ discovers a handful of outputs that fool $D$ and emits nearly identical samples while ignoring dataset diversity.
  - **WGAN / WGAN-GP:** Replaces JS divergence with the **Earth Mover's (Wasserstein-1) distance** using a Lipschitz-constrained critic (via weight clipping or gradient penalty), delivering smooth, informative gradients even when real and fake supports do not overlap.
- **Advantages:** Produces sharper, more realistic textures than pixel-wise MSE autoencoders.
- **Disadvantages:** Delicate hyperparameter balance (`lr=2e-4`, `β₁=0.5`), non-stationary losses that do not correlate monotonically with visual quality, and persistent mode-collapse risk.
- **When to use:** Understanding adversarial optimization, paired/unpaired translation (CycleGAN/pix2pix), and fast single-step image synthesis.

### 2.2 DCGAN (Deep Convolutional GAN)

- **How it works:** DCGAN stabilizes adversarial image generation using five empirical architectural guidelines:
  1. Replace pooling with **strided convolutions** ($D$) and **transposed convolutions** ($G$).
  2. Apply **BatchNorm** in both $G$ and $D$ (omitting it on $G$'s output and $D$'s input layer).
  3. Remove fully connected hidden layers.
  4. Use `ReLU` in $G$ (final `Tanh` mapping outputs to `[-1, 1]`).
  5. Use `LeakyReLU(0.2)` throughout $D$.
- **Advantages:** Dramatic leap in spatial coherence and stability over flattened MLP-GANs.
- **Disadvantages:** Struggles to scale cleanly past ~128×128 without progressive/style conditioning or spectral normalization.
- **When to use:** Clean convolutional baseline for unconditional image synthesis and representation inspection.

### 2.3 CycleGAN (Unpaired Image-to-Image Translation)

- **How it works:** When paired examples $(a_i, b_i)$ do not exist, CycleGAN trains **two generators** ($G_{A\to B}$, $G_{B\to A}$) and **two PatchGAN discriminators** ($D_A$, $D_B$) using **LSGAN (MSE)** adversarial loss plus two structural constraints:

  $$\mathcal{L}_{\text{cyc}} = \mathbb{E}_a[\lVert G_{B\to A}(G_{A\to B}(a)) - a \rVert_1] + \mathbb{E}_b[\lVert G_{A\to B}(G_{B\to A}(b)) - b \rVert_1]$$

  $$\mathcal{L}_{\text{id}} = \mathbb{E}_a[\lVert G_{B\to A}(a) - a \rVert_1] + \mathbb{E}_b[\lVert G_{A\to B}(b) - b \rVert_1]$$

  **Cycle-consistency ($\lambda_{\text{cyc}}=10$)** prevents mapping all photos to one arbitrary Monet painting; **identity loss ($\lambda_{\text{id}}=5$)** preserves color/tone composition; **InstanceNorm2d** normalizes style per image; **PatchGAN** scores overlapping local `N×N` patches (capturing painterly brushwork); and a **Replay Buffer (size 50)** stabilizes $D$ against oscillating generator updates.
- **Advantages:** Translates styles and textures with zero paired supervision.
- **Disadvantages:** Trains 4 networks simultaneously; excels at texture/color changes (Photo ↔ Monet, Horse ↔ Zebra) but struggles with large geometric/shape transformations.
- **When to use:** Domain adaptation, artistic style transfer, medical modality translation, and sim-to-real visual shifts where paired data is unavailable.

### 2.4 Scaling High-Resolution Synthesis: ProGAN & StyleGAN

- **Progressive Growing (ProGAN):** Starts training $G$ and $D$ on tiny `4×4` images, progressively fading in higher-resolution layers (`8×8 → 16×16 → … → 1024×1024`) so coarse structure stabilizes before fine detail.
- **StyleGAN:** Maps latent $z \to w$ through an 8-layer MLP **mapping network** (disentangling factors of variation), injects $w$ at every scale via **Adaptive Instance Normalization (AdaIN)** / weight demodulation, and adds per-pixel stochastic noise for crisp freckles, foliage, and ripples.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["Monet2Photo (1.2k Monet, 7k Photos)"] --> B["EDA Domain Comparison"]
    B --> C["Resize + Flip + Normalize [-1, 1]"]
    C --> D["Landscape Loader"]
    C --> E["Unpaired A/B Loader"]
    D --> F["Baseline MLP-GAN (32x32)"]
    D --> G["DCGAN (64x64)"]
    E --> H["CycleGAN (G_M2P, G_P2M + PatchGAN + Buffer)"]
    F --> I["Sample Grids, Loss Curves & Export"]
    G --> I
    H --> I
```

## 4. Inputs & Outputs

| Submodel | Input Shape | Architecture / Key Layers | Output Shape | Loss & Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline MLP-GAN** | `z: (B, 100)` | 3-layer MLP `G` (`Tanh`) + 3-layer MLP `D` (`Dropout 0.3`) | `(B, 3, 32, 32)` | BCE + smooth `0.9`; `loss_D/G` & grid |
| **DCGAN** | `z: (B, 100)` | 5× `ConvT` (`BN+ReLU+Tanh`) `G` + 5× `Conv` (`BN+LeakyReLU`) `D` | `(B, 3, 64, 64)` | BCE + smooth `0.9`; `loss_D/G` & grid |
| **CycleGAN (`G_P2M`, `G_M2P`)** | `(B, 3, H, W)` | `ReflectionPad` + 2× down + 4× ResBlock + 2× up + `InstanceNorm2d` | `(B, 3, H, W)` | LSGAN + `10·Cycle L1` + `5·ID L1` |
| **PatchGAN (`D_M`, `D_P`)** | `(B, 3, H, W)` | 4-layer strided conv critic + `InstanceNorm2d` + replay buffer | Patch logit map | LSGAN MSE loss |

### Key Design Choices

- **Normalization to `[-1, 1]` matching `Tanh`:** Keeps real and fake image distributions centered at zero with bounded dynamic range.
- **Adam with `β₁ = 0.5, β₂ = 0.999` & `N(0, 0.02)` init:** Lowering first-moment inertia from `0.9` to `0.5` prevents adversarial updates from overshooting oscillating equilibrium points.
- **One-sided label smoothing (`0.9` on real target):** Prevents `D` logits from shooting to $+\infty$ and starving `G` of informative gradients.
- **`InstanceNorm2d` + `ReflectionPad2d` in CycleGAN:** Preserves per-image color/contrast without batch mixing and avoids harsh dark border artifacts from zero padding.
- **Replay Buffer (50 images) + LSGAN MSE:** Smooths gradients and prevents `D` from overfitting strictly to the latest generator mini-batch.

## 5. Complexity & Model Assumptions

- **Parameter Footprint:** `MLP-GAN` (~1.2M), `DCGAN-G` (~3.6M, `<15 MB` checkpoint), `CycleGAN` (4 networks combined; ~6–8M with `ngf=32, n_res=4`).
- **Time & Memory Complexity:** Adversarial step runs $G$ forward + $D$ forward/backward twice per batch; CycleGAN executes 2 generators (forward + cycle + identity = 6 generator passes) and 2 PatchGANs per step, making it notably heavier per epoch than DCGAN.
- **Inductive Biases:** DCGAN assumes spatial locality & translation-consistent filters; CycleGAN assumes style transfer preserves underlying structural layout (approximate bijection between domains).
- **Convergence Notes:** Loss values oscillate around equilibrium (`loss_D ≈ 0.5–0.7` in BCE); always evaluate visual grids alongside loss curves!

## 6. Experimental Results & Diagnostic Visualizations

Executed locally on **NVIDIA GeForce GTX 1650 (CUDA 12.1)** with `FAST_MODE = True` (UC Berkeley `monet2photo`: **1,072 train / 121 test Monet paintings** and **6,287 train / 751 test landscape photos**, `GAN_IMG_SIZE = 64`, `CYCLE_IMG_SIZE = 64`, `MLP_EPOCHS = 5`, `DCGAN_EPOCHS = 8`, `CYCLE_EPOCHS = 3`, `SEED = 42`).

| Model | Final `loss_D` | Final `loss_G` | Cycle L1 | Identity L1 | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `mlp_gan` (`32×32`, 5 ep) | 0.4226 | 1.1689 | N/A | N/A | Flattened baseline — uniform grey noise |
| `dcgan` (`64×64`, 8 ep) | 0.3689 | 5.4842 | N/A | N/A | Horizon/sky color bands emerging; D slightly ahead |
| `cyclegan` (`Photo ↔ Monet`, 3 ep) | 0.4122 | 6.8152 | 0.4915 | 0.2345 | Monotonic `cyc_L1` drop (`0.616 → 0.527 → 0.491`) |

### Why Did X Happen?

- **Why did `mlp_gan` produce flat noisy squares after 5 epochs while `dcgan` already separated sky, horizon, and ground?** Flattened MLPs have zero spatial inductive bias and must learn pixel adjacency from scratch, whereas DCGAN's strided transposed convolutions share local filters and produce coherent low-frequency landscape structure within 8 epochs.
- **Why did `dcgan` `loss_G` spike to `12.06` at Epoch 2 and hover near `5.48` while `loss_D` stayed around `0.29–0.37`?** Classic **discriminator overpowering** (exactly as described in Section 2.1): early on, `D` easily separates real photos from soft synthetic textures, driving `BCE` gradients for `G` high before `G` recovers down to `4.86–5.48` by Epochs 4–8. Lowering `D`'s learning rate, adding instance noise, or training longer / using WGAN-GP balances the game.
- **Why are `CycleGAN` outputs soft at Epoch 3?** In `FAST_MODE` (`64×64`, 600 unpaired pairs × 3 epochs), `CycleGAN` has barely started learning Monet brushwork—yet `loss_G` (`8.34 → 7.21 → 6.82`), `cyc_L1` (`0.616 → 0.527 → 0.491`), and `id_L1` (`0.2345`) all dropped monotonically, and the reconstructed strip already retains tree/horizon/sphere layout. Flipping `FAST_MODE = False` (`128×128`, 25+ epochs on Colab GPU) yields gallery-grade painterly transfer.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| Real Monet vs. Photo row grid | Verify both unpaired domains loaded cleanly | Confirm distinct painterly vs. photographic statistics | Diverse scenes loaded cleanly across both domains (storm, vineyard, sunset, canyon, coast vs. 5 distinct Monet works) |
| MLP-GAN vs. DCGAN sample grids | Compare spatial coherence & mode diversity | Repeated blobs = mode collapse; varied skies/horizons = healthy `G` | `MLP-GAN` stays unstructured grey noise; `DCGAN` forms varied blue-sky/gold-ground horizons |
| Adversarial loss curves | Diagnose `D` vs. `G` balance over epochs | Healthy curves oscillate moderately; `D → 0` signals gradient starvation | `DCGAN` `loss_G` spiked to `12.1` at Ep 2 then stabilized near `5.5` while `loss_D` stayed ~`0.37` (early D advantage) |
| CycleGAN `Real → Fake → Rec` strip | Verify both style transfer and content retention | Fake Monet should keep photo layout with painterly color; `Rec ≈ Real` | Row-aligned layout (sunlit trees, pink beach, glass sphere) survives the round-trip after only 3 epochs; needs 25+ epochs for crisp detail |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs & Trade-Offs:**
  - *`FAST_MODE=False` (`CYCLE_IMG_SIZE=128`, `CYCLE_EPOCHS=25`):* Essential for crisp Monet brushstroke texture—short 3-epoch runs mainly shift global color palette.
  - *`λ_cyc` (`5–15`) & `λ_id` (`0–10`):* Higher `λ_cyc` preserves structure more rigidly (risking weaker stylization); dropping `λ_id` can invert sunset/sky hues arbitrarily.
  - *Learning Rate & Linear Decay:* Classic CycleGAN holds `2e-4` for the first half of training then decays linearly to `0`.
- **Limitations & Next Steps:** Classic GAN losses cannot quantitatively measure image realism or diversity alone—add **FID (Fréchet Inception Distance)** and **KID** evaluation, spectral normalization, or explore **Diffusion Models (DDPM / ControlNet)** for higher-fidelity style transfer.

## 8. Interview / Viva Q&A

### Project-Specific Questions

**Q1: Why does CycleGAN use `InstanceNorm2d` instead of `BatchNorm2d`?**
Style transfer depends on each *individual* image's contrast and palette; `BatchNorm` blends statistics across unrelated images in a batch, washing out target style cues.

**Q2: What happens in CycleGAN if you set the cycle-consistency weight `λ_cyc = 0`?**
The generators lose any incentive to preserve the input scene's structure; `G_P2M` can collapse to mapping *every* photo to the same single Monet painting that fools `D_M`.

### General Topic Interview Questions

**Q3: What is mode collapse in GANs and how do you mitigate it?**
Mode collapse occurs when the generator emits only a tiny subset of realistic outputs that reliably fool `D`, ignoring the full data distribution. Mitigations include **WGAN / WGAN-GP**, **LSGAN**, **minibatch discrimination**, **unrolled GANs**, and **replay buffers**.

**Q4: Why can a GAN's loss stay low (or zero) while generated images look terrible?**
Because GAN training is a two-player game, a near-zero `loss_D` simply means the discriminator easily crushes the generator, causing vanishing gradients so `G` stops improving. Visual metrics (FID/KID) and sample grids are mandatory.

**Q5: Why does CycleGAN use a PatchGAN discriminator rather than classifying the whole image as 1 scalar?**
A PatchGAN outputs a grid scoring overlapping `N×N` local patches as real/fake, explicitly focusing on high-frequency painterly textures with far fewer parameters and supporting arbitrary image resolutions.

**Q6: How does WGAN improve upon standard JS-divergence GANs?**
Standard JS divergence saturates to a constant when real and generated manifolds don't overlap (common early in training), giving zero gradient. Wasserstein-1 (Earth Mover's) distance provides smooth, meaningful gradients everywhere.

**Q7: What problem does the Replay Buffer solve in CycleGAN?**
Updating `D` on a random mix of current and previously generated fakes reduces oscillation and stops `D` from forgetting earlier mistakes the moment `G` shifts strategy.

**Q8: What is the Lipschitz constraint in WGAN / WGAN-GP, and why is it needed?**
Wasserstein-1 distance estimation requires the critic to be **1-Lipschitz** (bounded gradient norm `≤ 1`). WGAN originally used crude weight clipping; **WGAN-GP** enforces $\lVert \nabla_{\hat{x}} D(\hat{x}) \rVert_2 \approx 1$ smoothly via a gradient penalty.

**Q9: How do you quantitatively evaluate GAN image quality and diversity?**
Since `loss_D`/`loss_G` don't track visual quality, practitioners use **FID (Fréchet Inception Distance)** or **KID**, comparing the mean and covariance of deep Inception features between real and generated sets (lower = better).

**Q10: Why does CycleGAN need *both* forward (`A→B→A`) and backward (`B→A→B`) cycle losses?**
One-way consistency leaves the reverse domain unconstrained—so the opposite generator can still collapse multiple inputs into one mode. Enforcing both directions keeps the unpaired mapping approximately bijective.

**Q11: What is TTUR (Two Time-Scale Update Rule)?**
Using separate learning rates for `D` and `G` (often slightly higher for `D` with careful regularization/spectral norm) helps minimax optimization converge reliably to a stronger equilibrium.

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
      <td rowspan="3">Adversarial Objectives</td>
      <td>Minimax / Non-Saturating BCE</td>
      <td>Classic JS-divergence game; label smoothing prevents overconfident <i>D</i>.</td>
    </tr>
    <tr>
      <td>LSGAN (MSE)</td>
      <td>Least-squares objective providing smoother gradients than saturated log loss.</td>
    </tr>
    <tr>
      <td>WGAN / WGAN-GP</td>
      <td>Wasserstein-1 distance via 1-Lipschitz critic; eliminates vanishing gradients.</td>
    </tr>
    <tr>
      <td rowspan="3">Failure Modes</td>
      <td>Mode Collapse</td>
      <td>Generator ignores diversity and outputs only a few shapes that fool <i>D</i>.</td>
    </tr>
    <tr>
      <td>Vanishing Gradients</td>
      <td>An overpowering discriminator yields near-zero updates to <i>G</i>.</td>
    </tr>
    <tr>
      <td>Non-Convergence</td>
      <td>Minimax updates orbit around equilibrium instead of settling smoothly.</td>
    </tr>
    <tr>
      <td rowspan="3">GAN Architectures</td>
      <td>MLP-GAN</td>
      <td>Fully connected baseline; blurs spatial geometry on natural images.</td>
    </tr>
    <tr>
      <td>DCGAN</td>
      <td>Strided conv/ConvTranspose + BatchNorm + LeakyReLU + Tanh guidelines.</td>
    </tr>
    <tr>
      <td>ProGAN / StyleGAN</td>
      <td>Progressive resolution growing; mapping network + AdaIN style injection.</td>
    </tr>
    <tr>
      <td rowspan="4">CycleGAN Components</td>
      <td>Cycle-Consistency Loss</td>
      <td>Enforces <i>G</i><sub>B&rarr;A</sub>(<i>G</i><sub>A&rarr;B</sub>(<i>a</i>)) &asymp; <i>a</i> without paired training data.</td>
    </tr>
    <tr>
      <td>Identity Loss</td>
      <td>Preserves target-domain color/tone when input is already in target domain.</td>
    </tr>
    <tr>
      <td>PatchGAN Discriminator</td>
      <td>Scores local <i>N</i>&times;<i>N</i> patches to sharpen style and brushstroke textures.</td>
    </tr>
    <tr>
      <td>InstanceNorm / Replay Buffer</td>
      <td>Per-image style normalization; image history buffer stabilizes <i>D</i>.</td>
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
In Google Colab, Step 2 auto-installs packages and enables CUDA. Flip `FAST_MODE = False` for 128×128 CycleGAN Monet brushwork.

### PyTorch ↔ TensorFlow/Keras Quick Reference

| Keras / TensorFlow | PyTorch |
| :--- | :--- |
| Dual `tf.GradientTape` blocks | Separate `opt_D.step()` / `opt_G.step()` + `.detach()` |
| `tfa.layers.InstanceNormalization` | `nn.InstanceNorm2d` |
| `Conv2DTranspose` | `nn.ConvTranspose2d` |
| `tf.data` unpaired `zip(ds_a, ds_b)` | Dual-path `UnpairedDataset` + `DataLoader` |

### Runtime Outputs

- `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, `models/best_dcgan_gen.pt`
