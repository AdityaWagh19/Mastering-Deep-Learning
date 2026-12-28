# 06-GAN — Landscape Synthesis & Unpaired Monet Transfer (GAN → DCGAN → CycleGAN)

End-to-end PyTorch generative adversarial modeling project progressing through **Basic MLP-GAN → DCGAN → CycleGAN** on **Monet2Photo**, demonstrating both unconditional landscape synthesis and **unpaired Photo ↔ Monet style transfer**.

## Project Overview

- **Goal:** Show the dramatic leap from vanilla MLP-GAN to convolutional DCGAN on natural landscape generation, then train **CycleGAN** (dual ResNet generators + dual PatchGAN discriminators + cycle-consistency & identity losses) for unpaired domain translation.
- **Dataset:** **Monet2Photo** — Hugging Face `huggan/monet2photo` with automatic fallback to the official UC Berkeley CycleGAN archive (`monet2photo.zip`: **1,193 Monet paintings & 7,038 landscape photos**, 8,231 total images).
- **Primary Metrics:** Generator/Discriminator loss stability, **Cycle-Consistency L1**, **Identity L1**, and curated visual generation / translation grids.

## Syllabus Coverage (*Hands-On ML* Ch. 17 part 2 + Repo Scope)

- **GAN fundamentals:** minimax two-player game, alternating D/G training loops, binary cross-entropy vs. LSGAN (MSE) loss
- **Difficulties of training GANs:** Nash equilibrium instability, **mode collapse**, vanishing gradients, non-convergence, label smoothing, learning-rate balance
- **DCGAN guidelines:** strided convolutions & transposed convolutions, BatchNorm, `LeakyReLU`/`ReLU`, `Tanh` output normalization (`[-1, 1]`), no pooling layers
- **Advanced generative GANs (conceptual notes):** **Progressive Growing of GANs (ProGAN)**, **StyleGAN** (mapping network, AdaIN, style mixing, noise injection)
- **CycleGAN (unpaired image-to-image translation):** dual generators (`G_P2M`, `G_M2P`), **PatchGAN** discriminators (`D_P`, `D_M`), **InstanceNorm2d**, ResNet bottleneck blocks, **cycle-consistency loss**, **identity loss**, and **replay image buffer**

### PyTorch ↔ TensorFlow/Keras Concept Map

| Keras / TensorFlow | PyTorch Equivalent |
| :--- | :--- |
| Two `tf.GradientTape` blocks for D and G | Explicit `opt_D.step()` and `opt_G.step()` with `detach()` |
| `Conv2DTranspose` | `nn.ConvTranspose2d` (or `Upsample + Conv2d`) |
| `tfa.layers.InstanceNormalization` | `nn.InstanceNorm2d` |
| `tf.data` unpaired `zip(ds_a, ds_b)` | Dual `DataLoader` + random/cyclic pairing |

## Repository Layout

Strictly **notebook-only and self-contained**: `.gitignore`, `requirements.txt`, `README.md`, `walkthrough.ipynb`.

## Quickstart

```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```
In Google Colab, Step 2 auto-installs packages and enables CUDA. `FAST_MODE=True` runs compact, fast epochs (increase epochs for gallery-grade Monet brushwork).

## Expected Outputs (after running)

- `outputs/01_eda.png` — side-by-side real Monet paintings vs. natural landscape photos & RGB color stats
- `outputs/02_eval.png` — MLP-GAN vs. DCGAN generated grids, **CycleGAN Photo → Monet → Photo cycle strips**, and loss trajectories
- `outputs/metrics.json` — training loss diagnostics & final cycle/identity errors
- `models/best_dcgan_gen.pt` — lightweight DCGAN generator checkpoint
