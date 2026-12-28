# 05 — Autoencoders & VAE: Portrait Representation, Restoration & Latent Space Lab

An end-to-end PyTorch representation-learning study progressing from an **Undercomplete Linear Autoencoder (PCA equivalent) → Basic Convolutional AE → Denoising AE (Gaussian noise + cutout masking) → Variational Autoencoder (VAE)** with smooth latent-space interpolation.
Built on **CelebA** aligned RGB portraits via Hugging Face `nielsr/CelebA-faces` (**202,599 images, 1.39 GB**; `FAST_MODE` draws a **uniform random `12,000 / 1,500 / 1,500` sample** across the full dataset at `64×64`), avoiding both `torchvision` Google Drive limits and `flwrlabs/celeba`'s 11.7 GB identity-sorted shards.
**Headline Result:** **22.14 dB PSNR | 0.6939 SSIM** (`conv_ae`, **+2.65 dB / +0.115 SSIM** over `linear_ae`), **21.30 dB PSNR** restoring noisy + `16×16` cutout faces (`denoising_ae`), and **21.69 dB PSNR | 0.6914 SSIM | KL = 1.8117** (`conv_vae`, 12 epochs, CUDA).

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Name & Source** | CelebA — Hugging Face `nielsr/CelebA-faces` (1.39 GB, original unordered 202,599 portraits) |
| **Scale & Modality** | **202,599 aligned RGB portrait images** (`FAST_MODE` draws a uniform random `12,000 train / 1,500 val / 1,500 test` sample), center-cropped (`178×178`) and resized to `64×64` |
| **Target & Attributes** | Self-supervised identity target $\hat{x} \approx x$ (optional 40-attribute metadata available in full CelebA releases for latent attribute arithmetic) |
| **Key Challenges** | High pose/lighting/background variance, pixel-wise MSE blurriness on fine hair/teeth, trade-off between sharp reconstructions and smooth generative latent spaces (the VAE $\beta$-ELBO balance) |

## 2. Theoretical Foundations

### 2.0 Overview

Autoencoders learn compact latent representations $z = f_\phi(x)$ and reconstruct inputs $\hat{x} = g_\theta(z)$ without class labels. By imposing an **information bottleneck** (smaller latent dimension, noise corruption, sparsity penalty, or probabilistic KL prior), the model is forced to discard pixel-level redundancy and capture meaningful semantic factors of variation (pose, lighting, facial structure). Beyond compression and denoising, autoencoders support **unsupervised pretraining**, **anomaly detection** (high reconstruction error flags outliers), and **generative sampling** (VAEs).

### 2.1 Undercomplete Linear AE, Stacked AE & Weight Tying

- **How it works:** An undercomplete autoencoder maps $x \in \mathbb{R}^D \to z \in \mathbb{R}^d$ ($d \ll D$) and back via $\hat{x} = g(f(x))$. When both encoder and decoder are **linear** and trained with MSE loss, the learned subspace spans the exact same principal components as **PCA**. Stacking non-linear layers (**Stacked AE**) learns curved manifolds. **Tying weights** sets $W_{\text{dec}} = W_{\text{enc}}^\top$, halving parameter count and acting as a regularizer; **greedy layerwise pretraining** historically trained one shallow AE at a time to seed deep classifiers.
- **Advantages:** Simple closed-form connection to PCA; weight tying cuts memory; useful for visualizing high-dimensional datasets in 2D (t-SNE / UMAP on latent codes).
- **Disadvantages:** Deterministic point encodings leave "holes" in the latent space—arbitrary random codes decode into nonsense—and dense linear/MLP AEs ignore 2D spatial structure.
- **When to use:** Fast baseline compression, linear dimensionality checks, and tabular anomaly detection.

### 2.2 Convolutional, Recurrent & Sparse Autoencoders

- **How it works:**
  - **Convolutional AE:** Uses strided `Conv2d` downsampling and `ConvTranspose2d` (or `Upsample + Conv2d`) upsampling to preserve local spatial coherence on images.
  - **Recurrent AE:** Encodes sequences into a fixed latent vector using an LSTM/GRU and reconstructs them with a decoder RNN (useful for time-series anomaly detection and variable-length compression).
  - **Sparse AE:** Even *overcomplete* latent layers ($d > D$) avoid memorizing identity if penalized with L1 activity regularization or a **KL sparsity penalty** pushing average neuron activation $\hat{\rho}_j$ toward small target $\rho$ (e.g., `0.05`).
- **Advantages:** Spatial weight sharing (Conv AE) drastically boosts image sharpness; sparse codes behave like interpretable dictionary features.
- **Disadvantages:** `ConvTranspose2d` can create subtle checkerboard artifacts if stride/kernel ratios aren't chosen carefully (`k=4, s=2, p=1` avoids this).
- **When to use:** Image/audio compression and spatial restoration (Conv AE); multivariate sensor anomaly detection (Recurrent AE); interpretable feature discovery (Sparse AE).

### 2.3 Denoising Autoencoder (DAE)

- **How it works:** Instead of reconstructing clean input from itself, the encoder receives a corrupted version $\tilde{x} \sim q(\tilde{x} \mid x)$ (Gaussian noise, dropout zeroing, or rectangular cutout patches) and minimizes $\lVert g(f(\tilde{x})) - x \rVert_2^2$. Intuitively, the model learns a vector field projecting noisy off-manifold points back onto the true data manifold.
- **Advantages:** Prevents trivial identity copying even in high-capacity bottlenecks; directly solves restoration, inpainting, and robustness tasks.
- **Disadvantages:** Learned denoising strength is tied to the corruption distribution used during training.
- **When to use:** Image restoration, masked inpainting, sensor denoising, and self-supervised pretraining.

### 2.4 Variational Autoencoder (VAE), Reparameterization Trick & ELBO

- **How it works:** A VAE replaces deterministic codes with a probabilistic posterior $q_\phi(z \mid x) = \mathcal{N}(\mu_\phi(x), \mathrm{diag}(\sigma_\phi^2(x)))$ regularized toward a unit Gaussian prior $p(z) = \mathcal{N}(0, I)$. Training maximizes the **Evidence Lower Bound (ELBO)**—equivalently minimizing:

  $$\mathcal{L}_{\text{VAE}}(x) = \underbrace{\mathbb{E}_{q_\phi(z|x)}\!\left[-\log p_\theta(x \mid z)\right]}_{\text{Reconstruction (MSE / BCE)}} + \beta \cdot \underbrace{D_{\text{KL}}\!\left(\mathcal{N}(\mu, \sigma^2) \,\|\, \mathcal{N}(0, I)\right)}_{-\frac{1}{2}\sum_j \left(1 + \log\sigma_j^2 - \mu_j^2 - \sigma_j^2\right)}$$

  Because direct sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ blocks backpropagation, the **reparameterization trick** moves stochasticity outside the graph:

  $$z = \mu + \sigma \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I)$$

  enabling exact gradients with respect to $\mu$ and $\log\sigma^2$.
- **Advantages:** Continuous, hole-free latent space allowing true generative sampling, smooth interpolations, and **semantic attribute arithmetic** ($z_{\text{edit}} = z + \alpha(\bar{z}_{\text{attr}+} - \bar{z}_{\text{attr}-})$).
- **Disadvantages:** Factorized pixel-wise reconstruction loss averages over plausible modes, producing softer/blurrier samples than GANs or Diffusion models; overly high $\beta$ causes **posterior collapse**.
- **When to use:** Controllable latent representation learning, smooth interpolation, anomaly density estimation, and stable generative baselines ($\beta$-VAE for disentanglement).

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["CelebA (HF flwrlabs/celeba)"] --> B["EDA & Attribute Prevalence"]
    B --> C["CenterCrop(178) + Resize(64x64)"]
    C --> D["Train/Val/Test DataLoaders"]
    D --> E["Linear AE (PCA Baseline)"]
    D --> F["Conv AE (4-Stage Enc/Dec)"]
    D --> G["Denoising AE (Noise + Cutout)"]
    D --> H["Conv VAE (mu, logvar, Reparam)"]
    E --> I["MSE / PSNR / SSIM Eval"]
    F --> I
    G --> I
    H --> J["Latent Interpolation & Export"]
    I --> J
```

## 4. Inputs & Outputs

| Submodel | Input Shape | Architecture / Key Layers | Output Shape | Loss & Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline Linear AE** | `(B, 3, 64, 64)` | Flatten → `Linear(12288, 128)` → `Linear(128, 12288)` + `Sigmoid` | `(B, 3, 64, 64)` | MSE; PSNR & SSIM |
| **Conv AE** | `(B, 3, 64, 64)` | 4× `Conv(k=4,s=2,p=1)` + BN + `LeakyReLU` → `z=128` → 4× `ConvT` | `(B, 3, 64, 64)` | MSE; PSNR & SSIM |
| **Denoising AE** | `(B, 3, 64, 64)` corrupt | Same Conv AE trained on Gaussian noise (`σ=0.2`) + `16×16` cutout | `(B, 3, 64, 64)` clean | MSE vs. clean; PSNR & SSIM |
| **Conv VAE** | `(B, 3, 64, 64)` | Conv enc → `(μ, logσ²)` (`d=128`) → reparam → ConvT dec | `(B, 3, 64, 64)` + `μ, logσ²` | MSE + `β·KL` (`β=1e-3`); PSNR, SSIM, KL |

### Key Design Choices

- **Hugging Face `flwrlabs/celeba` over `torchvision.datasets.CelebA`:** Avoids frequent Google Drive quota/download failures while keeping identical train/val/test splits and attribute columns.
- **Pixel range `[0, 1]` with final `Sigmoid`:** Aligns directly with `data_range=1.0` for standard `PSNR` and `SSIM` perceptual evaluation.
- **`k=4, s=2, p=1` in both `Conv2d` and `ConvTranspose2d`:** Exact power-of-two halving/doubling (`64 → 32 → 16 → 8 → 4 → … → 64`) that eliminates uneven output padding and minimizes checkerboard artifacts.
- **Combined Gaussian noise + random rectangular cutout in DAE:** Tests both global denoising and semantic inpainting (forcing the model to infer occluded eyes/cheeks from surrounding structure).
- **Small `β = 1e-3` on mean MSE:** Balances KL regularization smoothness against sharp facial reconstructions without triggering posterior collapse (where `KL → 0` and the decoder ignores `z`).

## 5. Complexity & Model Assumptions

- **Parameter Count:** `LinearAE` (~3.2M params, dominated by `12288 × 128` dense weights) vs. `ConvAE` (~2.8M params with much richer spatial hierarchy) and `ConvVAE` (~3.3M params adding second `logvar` head).
- **Time & Memory Complexity:** $O(B \cdot H W \cdot C_{\text{in}} C_{\text{out}} k^2)$ per conv layer; `64×64` fits effortlessly in single-GPU VRAM at `BATCH_SIZE=128`.
- **Inductive Biases:** Assumes natural aligned faces lie on a low-dimensional smooth manifold (`d=128`) and, in VAE, that latent factors follow an isotropic standard normal prior.
- **Convergence Notes:** Reconstruction MSE drops quickly in epochs 1–3; perceptual sharpness improves slowly afterward, while VAE KL typically stabilizes after an initial balance phase.

## 6. Experimental Results & Diagnostic Visualizations

Executed locally on **NVIDIA GeForce GTX 1650 (CUDA 12.1)** with `FAST_MODE = True` (**uniform random sample** from `nielsr/CelebA-faces`: `12,000 train / 1,500 val / 1,500 test`, `IMG_SIZE = 64`, `LATENT_DIM = 128`, `EPOCHS = 12`, `BATCH_SIZE = 128`, `SEED = 42`; RAM footprint `~184 MB`). *This re-run replaced the initial sequential `flwrlabs/celeba` slice, which had been identity-sorted and skewed toward repeated poses of fewer individuals.*

| Model | Recon MSE | PSNR (dB) | SSIM | KL Divergence |
| :--- | :---: | :---: | :---: | :---: |
| `linear_ae` | 0.01236 | 19.50 | 0.5791 | N/A |
| **`conv_ae`** | **0.00655** | **22.14** | **0.6939** | N/A |
| `denoising_ae` *(vs. clean)* | 0.00796 | 21.30 | 0.6620 | N/A |
| `conv_vae` | 0.00716 | 21.69 | 0.6914 | 1.8117 |

### Why Did X Happen?

- **Why did `conv_ae` cut MSE nearly in half vs. `linear_ae` (`0.01236 → 0.00655`, `+2.65 dB` PSNR)?** Convolutions share spatial kernels across the portrait grid, capturing crisp hairlines, collars, and facial proportions cleanly—whereas `LinearAE` flattens pixels and leaves noticeable grain and heavy halo blur.
- **Why did `denoising_ae` outperform `linear_ae` even on *clean* targets from corrupted inputs (`21.30` vs. `19.50 dB`)?** Training on Gaussian noise (`σ=0.2`) plus random `16×16` black square cutouts forces the encoder–decoder to infer occluded facial regions from global context, erasing every black box cleanly across all 4 diverse faces in Row 3.
- **Why did `conv_vae` nearly match `conv_ae` on SSIM (`0.6914` vs. `0.6939`) with `KL = 1.8117`?** With 12 epochs on a truly diverse random sample and mild `β = 1e-3`, the KL term regularizes posteriors smoothly without posterior collapse (`KL → 0`), producing seamless morphing between two distinct identities & backgrounds in Row 4 (`α = 0.00 → 1.00`).
- **Why did switching from `flwrlabs/celeba` to `nielsr/CelebA-faces` improve both quality and storage?** `flwrlabs/celeba` (**11.73 GB**) sorted rows strictly by `celeb_id`, skewing sequential slices. `nielsr/CelebA-faces` (**1.39 GB**) lets us sample uniformly across all 202,599 real CelebA faces, fixing diversity and improving DAE/VAE generalization (`+0.39 dB` / `+0.25 dB` PSNR).

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| Sample CelebA grid | Verify alignment, crop framing, and identity diversity | Consistent eye/nose alignment across varied people enables generalizable latent codes | 12 distinct faces spanning ages, genders, ethnicities, glasses, expressions & backgrounds |
| Original vs. Linear vs. Conv AE rows | Side-by-side qualitative sharpness check | Notice facial contours, hair, and background fidelity gains from convs | `ConvAE` cleanly reconstructs distinct face shapes and backgrounds vs. grainy, blurred `LinAE` |
| Corrupted vs. DAE Restored rows | Evaluate denoising & cutout inpainting directly | Smooth recovery of occluded patches indicates manifold learning | Heavy RGB noise and `16×16` black cutouts are completely removed and coherently filled in |
| VAE latent interpolation (`α=0…1`) | Verify smooth, hole-free generative latent space | Gradual morphing between distinct faces with no broken frames proves healthy KL | Seamless morph from dark-background smiling portrait (`#0`) to blue-background portrait (`#1`) |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs & Trade-Offs:**
  - *Latent Dimension (`64–256`):* Larger `d` boosts PSNR/SSIM toward near-copying but weakens compression and disentanglement.
  - *VAE `β` Weight (`1e-4–1e-2`):* Higher `β` produces smoother Gaussian latents and disentangled axes ($\beta$-VAE) at the expense of blurrier faces.
  - *Corruption Strength (`noise_std`, `mask_size`):* Stronger corruption forces deeper semantic inpainting but lowers reconstruction fidelity on fine details.
- **Limitations & Next Steps:** Pixel-wise MSE blurs high-frequency textures (eyelashes, background edges). Add **perceptual (VGG feature) loss**, **KL annealing (cyclical warmup)**, **VQ-VAE** discrete codebooks, or **attribute-vector editing** using the loaded CelebA attributes for next-level results.

## 8. Interview / Viva Q&A

### Project-Specific Questions

**Q1: Why does `ConvAE` beat `LinearAE` in PSNR/SSIM even with fewer parameters?**
Convolutions exploit spatial locality and weight sharing across pixels, reconstructing coherent edges and facial symmetry rather than learning independent dense correlations across all `12,288` flattened values.

**Q2: Why did we evaluate `Denoising AE` against the *clean* ground-truth image rather than the corrupted input?**
Scoring against the noisy input would reward memorizing noise/cutouts; scoring against the clean target directly measures true restoration quality.

### General Topic Interview Questions

**Q3: What is the fundamental difference between a standard Autoencoder and a VAE?**
A standard AE learns a deterministic point code prone to "holes" in latent space (good for compression/denoising). A VAE maps each input to a probability distribution $(\mu, \sigma^2)$ regularized toward $\mathcal{N}(0, I)$, enabling continuous sampling and smooth interpolation.

**Q4: Why is the reparameterization trick required in VAEs?**
Sampling $z \sim \mathcal{N}(\mu, \sigma^2)$ directly is stochastic and non-differentiable, blocking gradients. Rewriting $z = \mu + \sigma \odot \epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$ pushes randomness outside the gradient path so backprop flows cleanly through $\mu$ and $\sigma$.

**Q5: What role does the KL Divergence term play in the VAE ELBO?**
It penalizes learned posteriors that drift far from the standard normal prior—preventing the encoder from packing tiny isolated Gaussians far apart and preserving a smooth, sampleable latent manifold.

**Q6: When does an undercomplete linear autoencoder equal PCA?**
When both encoder and decoder are linear, inputs are zero-centered, and loss is MSE, the optimal weight matrices span the exact subspace of the top-$d$ principal components (though individual axes may differ by an orthogonal rotation).

**Q7: Why are VAE reconstructions typically blurrier than GAN images?**
Pixel-wise MSE/BCE averages across multiple plausible high-frequency outputs when uncertainty exists, while adversarial discriminators reward committing sharply to a single realistic mode.

**Q8: Can a vanilla (deterministic) Autoencoder be used as a generative model?**
Not reliably—its latent space is unregularized and full of empty "holes," so random latent samples decode into distorted artifacts. A **VAE** enforces a smooth prior $\mathcal{N}(0, I)$ so arbitrary samples decode cleanly.

**Q9: What is posterior collapse in a VAE, and how do you fix it?**
When KL weight $\beta$ is too strong (or the decoder is overly powerful), the encoder collapses $q(z|x) \to \mathcal{N}(0, I)$ (`KL ≈ 0`) and the decoder ignores `z`. Fix with **KL annealing** (gradual warmup), lower `β`, or **free bits**.

**Q10: How do Denoising Autoencoders intuitively prevent identity memorization?**
By corrupting inputs with noise or masks and scoring against the *clean* target, the model cannot just copy pixels—it learns a vector field projecting corrupted off-manifold inputs back onto the true data manifold.

**Q11: How can an *overcomplete* autoencoder ($d > D$) still learn useful features?**
By adding a **sparsity penalty** (L1 activity or KL target sparsity $\rho \ll 1$) or noise corruption, preventing identity copying and producing interpretable dictionary-like hidden features.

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
      <td rowspan="3">Bottleneck Types</td>
      <td>Undercomplete Linear AE</td>
      <td><i>d</i> &lt; <i>D</i> with linear layers &amp; MSE spans the PCA subspace.</td>
    </tr>
    <tr>
      <td>Stacked / Tied-Weight AE</td>
      <td>Deep non-linear layers; tying <i>W</i><sub>dec</sub> = <i>W</i><sub>enc</sub><sup>&top;</sup> halves params &amp; regularizes.</td>
    </tr>
    <tr>
      <td>Sparse AE</td>
      <td>L1 or KL activity penalty keeps overcomplete hidden units mostly inactive.</td>
    </tr>
    <tr>
      <td rowspan="3">Specialized AEs</td>
      <td>Convolutional AE</td>
      <td>Conv / ConvTranspose hierarchy preserving 2D image structure cleanly.</td>
    </tr>
    <tr>
      <td>Recurrent AE</td>
      <td>LSTM/GRU encoder&ndash;decoder compressing variable-length sequences.</td>
    </tr>
    <tr>
      <td>Denoising AE (DAE)</td>
      <td>Recovers clean targets from noisy or cutout-masked inputs via manifold projection.</td>
    </tr>
    <tr>
      <td rowspan="3">Variational AE (VAE)</td>
      <td>ELBO Objective</td>
      <td>Balances reconstruction likelihood minus &beta; &middot; <i>D</i><sub>KL</sub>(<i>q</i>(<i>z</i>|<i>x</i>) &#x2016; <i>p</i>(<i>z</i>)).</td>
    </tr>
    <tr>
      <td>Reparameterization Trick</td>
      <td><i>z</i> = &mu; + &sigma; &odot; &epsilon;, &epsilon; ~ <i>N</i>(0, <i>I</i>), enabling exact gradients through sampling.</td>
    </tr>
    <tr>
      <td>Posterior Collapse</td>
      <td>Failure where KL &rarr; 0 and the decoder ignores latent variable <i>z</i>.</td>
    </tr>
    <tr>
      <td rowspan="2">Evaluation Metrics</td>
      <td>MSE / PSNR (dB)</td>
      <td>Pixel-level distortion; higher PSNR indicates closer fidelity on log scale.</td>
    </tr>
    <tr>
      <td>SSIM</td>
      <td>Structural Similarity comparing luminance, contrast, and local texture patterns.</td>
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
Set `FAST_MODE = False` to scale from 12k to 60k CelebA portraits and 20 epochs. In Google Colab, Step 2 auto-installs packages and selects CUDA.

### PyTorch ↔ TensorFlow/Keras Quick Reference

| Keras / TensorFlow | PyTorch |
| :--- | :--- |
| `DenseTranspose` (tied weights) | `F.linear(x, enc.weight.t(), bias)` |
| Custom `Sampling` layer | `mu + torch.randn_like(std) * std` |
| `model.add_loss(kl)` | Explicit `recon + beta * kl` in loop |
| `Conv2DTranspose` | `nn.ConvTranspose2d` |

### Runtime Outputs

- `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, `models/best_vae.pt`
