# Mastering-Deep-Learning

<p align="center"><img src="./readme.jpg" alt="Mastering Deep Learning" width="100%" /></p>

I built this repository to learn core deep learning concepts from the ground up by implementing, training, and debugging real end-to-end PyTorch projects—no toy clichés, just self-contained notebooks covering theory, ablations, diagnostics, and honest results. Every module runs cleanly both locally and in Google Colab, complete with visualizations and interview-ready notes.

IT'S A GREAT LOCK-IN SEASON.

## Repository Structure

| Module | Topics | Dataset | Headline Result (`FAST_MODE`) |
| :--- | :--- | :--- | :--- |
| [01-MLP-and-Training](./01-MLP-and-Training) | backprop, activations, optimizers, regularization | Forest Covertype (`581k × 54`, 7 classes) | **84.16% Acc \| 0.7656 Macro F1** (`ResMLP`) |
| [02-CNN](./02-CNN) | LeNet, VGG, ResNet, Grad-CAM | EuroSAT (`27k`, `64×64` RGB, 10 classes) | **96.80% Acc \| 0.9672 Macro F1** (`ResNet-18` TL) |
| [03-Sequence-Models](./03-Sequence-Models) | RNN, LSTM, GRU, Conv1D–BiGRU | Jena Climate (`420k`, 10-min weather) | **2.19°C MAE** (`t+24h`) \| **1.75°C avg** (`1–24h`) |
| [04-Transformers](./04-Transformers) | attention, encoder, decoder, beam search | Multi30k EN–DE (`31k` pairs) | **22.73 BLEU \| 7.82 PPL** (`beam=3`) |
| [05-Autoencoders](./05-Autoencoders) | basic, denoising, VAE | CelebA (`nielsr/CelebA-faces`, `202k` faces) | **22.14 dB PSNR** (`ConvAE`) \| **KL=1.81** (`VAE`) |
| [06-GAN](./06-GAN) | basic, DCGAN, CycleGAN | Monet2Photo (`8.2k` unpaired images) | **Cycle L1 `0.616 → 0.4915`** (`Photo ↔ Monet`) |
| [07-GNN](./07-GNN) | GCN, GAT, over-smoothing | `ogbn-arxiv` (`169k` nodes, `1.17M` edges) | **68.92% Acc** (`GCN`) \| **0.4588 F1** (`GAT`) |
