# 05-Autoencoders — Portrait Representation, Restoration & Generative Latent Space Lab

End-to-end PyTorch representation-learning project progressing from **Undercomplete Linear AE (PCA equivalent) → Basic Convolutional AE → Denoising AE (noise + cutout masking) → Variational Autoencoder (VAE)** on **CelebA** aligned face portraits.

## Project Overview

- **Goal:** Learn compact latent representations of human portraits for faithful reconstruction, corrupted-image restoration, smooth latent interpolation, and attribute-vector arithmetic (e.g., *Smiling*, *Eyeglasses*).
- **Dataset:** **CelebA** — Hugging Face `flwrlabs/celeba` *(avoids `torchvision` Google Drive quota errors)* — **202,599 aligned RGB portraits** (`162,770 train / 19,867 val / 19,962 test`) with **40 binary facial attributes**.
- **Primary Metrics:** **MSE / L1 Reconstruction Error**, **PSNR (dB)**, **SSIM**, and **KL Divergence** (for VAE regularization).

## Syllabus Coverage (*Hands-On ML* Ch. 17 part 1)

- **Efficient data representations & PCA:** undercomplete linear autoencoder vs. Principal Component Analysis
- **Stacked & deep autoencoders:** visualization of reconstructions & 2D latent space projections (t-SNE/PCA), unsupervised pretraining, **tying weights** (transpose-tied encoder/decoder), greedy layerwise training
- **Specialized autoencoders:** **Convolutional Autoencoder**, **Recurrent Autoencoder** (sequence-to-sequence compression note), **Denoising Autoencoder** (Gaussian noise + dropout/cutout masking), **Sparse Autoencoder** (L1 / KL sparsity penalty notes)
- **Variational Autoencoders (VAE):** probabilistic latent space `q(z|x) = N(μ, σ²)`, **reparameterization trick**, ELBO (`recon + β·KL`), sampling new portraits, linear latent interpolation & semantic attribute arithmetic

### PyTorch ↔ TensorFlow/Keras Concept Map

| Keras / TensorFlow | PyTorch Equivalent |
| :--- | :--- |
| `DenseTranspose` (tied weights) | `F.linear(x, enc_layer.weight.t(), bias)` |
| Custom `Sampling` layer (`tf.random.normal`) | `mu + eps * torch.exp(0.5 * logvar)` |
| `model.add_loss(kl_loss)` | Explicit `recon_loss + beta * kl_loss` in training step |
| `Conv2DTranspose` | `nn.ConvTranspose2d` (or `Upsample + Conv2d`) |

## Repository Layout

Strictly **notebook-only and self-contained**: `.gitignore`, `requirements.txt`, `README.md`, `walkthrough.ipynb`.

## Quickstart

```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```
Set `FAST_MODE=True` (default) to use a clean 15k portrait subset for fast turnaround, or `FAST_MODE=False` to train on a much larger slice / full CelebA.

## Expected Outputs (after running)

- `outputs/01_eda.png` — sample aligned portraits + facial attribute frequency bar chart
- `outputs/02_eval.png` — side-by-side reconstructions (Linear vs. Conv AE), denoising restorations (Noisy/Masked → Restored → Clean), **VAE latent interpolation strip**, and attribute-arithmetic edit
- `outputs/metrics.json` — MSE, PSNR, SSIM & KL metrics across all variants
- `models/best_vae.pt` — lightweight VAE checkpoint
