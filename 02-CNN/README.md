# 02 — CNNs: Satellite Land-Use Recognition Benchmark (LeNet, VGG, ResNet)

An end-to-end PyTorch computer vision study tracing the architectural evolution of Convolutional Neural Networks—from a **compact 2-block baseline → LeNet-5 → VGG-style CNN → ResNet-34 (from scratch) → Pretrained ResNet-18 fine-tuning**—with **Grad-CAM** interpretability overlays.
Evaluated on **EuroSAT** (**27,000 Sentinel-2 RGB satellite images, 64×64, 10 balanced land-cover classes**) using rotation/flip augmentations natural to nadir remote sensing.
**Headline Result:** **96.80% Test Accuracy | 0.9672 Macro F1** (`resnet18_pretrained`, `52.35s` on GTX 1650, `FAST_MODE` 10k stratified split) — **+34.0 points** over `lenet5` (`62.80%`) and **+14.1 points** over `vgg_mini` (`82.73%`).

## 1. Dataset Card

| Attribute | Details |
| :--- | :--- |
| **Name & Source** | EuroSAT — `torchvision.datasets.EuroSAT` (Sentinel-2 satellite imagery) |
| **Scale & Modality** | **27,000 RGB images (64 × 64 × 3)** across 10 land-use/land-cover categories (~2,000–3,000 per class) |
| **Target & Classes** | `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake` |
| **Key Challenges** | Fine-grained spectral/texture similarity (e.g., `AnnualCrop` vs. `PermanentCrop`, `Highway` vs. `River`), arbitrary orientation (requiring flip/rotation invariance), and modest resolution (64×64) where overly aggressive early downsampling destroys spatial detail |

## 2. Theoretical Foundations

### 2.0 Overview

Inspired by local receptive fields in the biological **visual cortex**, Convolutional Neural Networks exploit two strong geometric priors: **locality** (nearby pixels correlate strongly) and **translation equivariance** (the same edge or texture detector applies everywhere). Rather than connecting every pixel to every hidden unit, small shared kernels $K \in \mathbb{R}^{C_{\text{out}} \times C_{\text{in}} \times k \times k}$ slide across feature maps, drastically cutting parameter counts while building hierarchical representations: edges → textures → motifs → global land-cover patterns.

For an input of size $H_{\text{in}}$, kernel $k$, padding $p$, and stride $s$, output spatial resolution is:

$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1$$

Activation memory—not just weight count—often dominates GPU VRAM in early high-resolution layers.

### 2.1 Convolution & Pooling Layers

- **How it works:** Each output channel computes a learned linear combination of input channels inside local $k \times k$ patches plus bias. **Pooling layers** (`MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`) reduce spatial dimensions, expand the downstream **receptive field**, and provide local shift invariance. Global Average Pooling collapses $(C, H, W) \to (C, 1, 1)$, replacing parameter-heavy fully connected classifiers.
- **Advantages:** Order-of-magnitude fewer parameters than dense layers; built-in shift equivariance and multi-scale hierarchy.
- **Disadvantages:** Strided convolutions and pooling discard exact pixel coordinates; standard convs lack explicit long-range global context at early layers.
- **When to use:** Any grid-structured modality (RGB imagery, satellite tiles, spectrograms, 2D physical fields).

### 2.2 Classic Architectures: LeNet-5, AlexNet, GoogLeNet & VGGNet

- **How it works:**
  - **LeNet-5 (1998):** Alternating `5×5` convolutions, `AvgPool`, and `Tanh` activations feeding small dense layers.
  - **AlexNet (2012):** Larger `ReLU` stacks, overlapping max-pooling, data augmentation, and Dropout for GPU-scale ImageNet classification.
  - **GoogLeNet / Inception (2014):** Parallel multi-branch filters (`1×1` bottleneck, `3×3`, `5×5`, pooling) concatenated along channels to capture multi-scale context efficiently.
  - **VGGNet (2014):** Uniform stacks of small `3×3` convolutions. Two stacked `3×3` layers match a `5×5` receptive field with fewer parameters ($18C^2$ vs. $25C^2$) and double the non-linearities; three `3×3` layers match `7×7` ($27C^2$ vs. $49C^2$).
- **Advantages:** Clean conceptual progression from compact edge detectors (LeNet) to deep, expressive texture hierarchies (VGG) and multi-scale efficiency (Inception).
- **Disadvantages:** Classic VGG-16/19 carries ~138M parameters (mostly in its dense head) and high activation memory; deep plain nets degrade without skip connections.
- **When to use:** **LeNet** for ultra-fast sanity baselines; **VGG** as a texture-rich pedagogical benchmark; **Inception** when multi-scale objects coexist in one frame.

### 2.3 ResNet, Xception & SENet

- **How it works:** Deep *plain* networks suffer the **degradation problem** (higher *training* error with added depth) caused by optimization difficulty. **ResNet** adds identity skip connections so blocks learn a residual correction $y = F(x) + x$. During backpropagation:

  $$\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y} \left( \frac{\partial F}{\partial x} + 1 \right)$$

  The **$+1$** term creates an unimpeded gradient highway to early layers. Deeper variants (**ResNet-50/101/152**) replace two `3×3` convs with **Bottleneck blocks** (`1×1` reduce → `3×3` → `1×1` expand). **Xception** replaces standard convs with **depthwise separable convolutions** (spatial per-channel conv + pointwise `1×1` mixing), cutting FLOPs sharply. **SENet** (Squeeze-and-Excitation) adds lightweight channel attention via global pooling → bottleneck MLP → sigmoid rescaling.
- **Advantages:** Trains dozens to hundreds of layers reliably; high accuracy-per-FLOP; strong transferable features across vision tasks.
- **Disadvantages:** More architectural boilerplate than plain sequential stacks; full ResNets still need regularization and augmentation on small datasets.
- **When to use:** **ResNet-18/34/50** is the reliable default backbone for image classification, detection, and transfer learning; **Xception/MobileNet** for edge/mobile latency budgets; **SENet** blocks as low-cost drop-in accuracy boosts.

### 2.4 Transfer Learning, Detection, Segmentation & Grad-CAM

- **Transfer Learning:** Fine-tuning an ImageNet-pretrained backbone adapts generic edge/texture filters to specialized domains with far fewer labeled images and epochs.
- **Beyond Classification:**
  - *Classification + Localization:* Shared backbone feeding both class logits and a 4-value bounding-box regression head.
  - *Object Detection (**YOLO**, Faster R-CNN):* Predicts class probabilities and box coordinates directly on spatial grids (**FCN** converts dense heads into `1×1` convolutions for arbitrary input sizes).
  - *Semantic Segmentation (U-Net / FCN):* Encoder–decoder upsampling with skip connections restores crisp per-pixel class labels.
- **Grad-CAM:** Global-average-pools target-class gradients at the final conv layer to weight forward feature maps:

  $$\alpha_k^c = \frac{1}{HW} \sum_{i,j} \frac{\partial Y^c}{\partial A_{i,j}^k}, \qquad L_{\text{Grad-CAM}}^c = \mathrm{ReLU}\!\left(\sum_k \alpha_k^c A^k\right)$$

  producing a spatial saliency overlay showing *where* the network looked.

## 3. Pipeline Architecture

```mermaid
flowchart LR
    A["EuroSAT (27k, 64x64 RGB)"] --> B["EDA & Channel Stats"]
    B --> C["Stratified Split (70/15/15)"]
    C --> D["Augmentation (Flips, Rot15) + Normalize"]
    D --> E["PyTorch DataLoaders"]
    E --> F["Baseline 2-Block CNN"]
    E --> G["LeNet-5 (RGB 64x64)"]
    E --> H["VGG-Mini (BN + Dropout)"]
    E --> I["ResNet-34 (Scratch)"]
    E --> J["ResNet-18 (Pretrained Fine-Tune)"]
    F --> K["Eval, Grad-CAM & Export"]
    G --> K
    H --> K
    I --> K
    J --> K
```

## 4. Inputs & Outputs

| Submodel | Input Shape | Architecture / Key Layers | Output Shape | Loss & Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline CNN** | `(B, 3, 64, 64)` | 2× (`Conv3×3 + ReLU + MaxPool`) + GAP + Linear | `(B, 10)` logits | Cross-Entropy; Acc & Macro F1 |
| **LeNet-5** | `(B, 3, 64, 64)` | `5×5` convs + `Tanh` + `AvgPool` + GAP + MLP | `(B, 10)` logits | Cross-Entropy; Acc & Macro F1 |
| **VGG-Mini** | `(B, 3, 64, 64)` | 4 stages of stacked `3×3` convs (`32→64→128→256`) + BN + Dropout | `(B, 10)` logits | Cross-Entropy; Acc & Macro F1 |
| **ResNet-34 (Scratch)** | `(B, 3, 64, 64)` | `3×3` stem + stages `[3, 4, 6, 3]` BasicBlocks + GAP + FC | `(B, 10)` logits | Cross-Entropy; Acc & Macro F1 |
| **ResNet-18 (Pretrained)** | `(B, 3, 64, 64)` | ImageNet-pretrained `models.resnet18` + replaced 10-class head | `(B, 10)` logits | Cross-Entropy; Acc, Macro F1 & Grad-CAM |

### Key Design Choices

- **Vertical + horizontal flips & ±15° rotation:** Satellite patches have no canonical "up" direction, making geometric invariance physically valid and strongly regularizing.
- **`3×3` stride-1 stem on ResNet-34 (instead of ImageNet's `7×7` stride-2 + MaxPool):** Preserves spatial resolution on 64×64 patches so fine roads and rivers aren't blurred away in layer 1.
- **Global Average Pooling (`AdaptiveAvgPool2d(1)`):** Replaces massive dense flatten layers (the main weakness of classic VGG), sharply curbing parameter count and overfitting.
- **Lower LR (`3e-4`) for pretrained ResNet-18 vs. `1e-3` from scratch:** Protects pretrained low-level filters from destructive early gradient updates.
- **Grad-CAM on the final conv layer:** Verifies the model focuses on physical land features (rivers, highways, roofs) rather than border artifacts.

## 5. Complexity & Model Assumptions

- **Conv Complexity:** A single 2D conv layer has $C_{\text{out}}(C_{\text{in}} k^2 + 1)$ parameters and $O(B \cdot H_{\text{out}} W_{\text{out}} \cdot C_{\text{out}} C_{\text{in}} k^2)$ FLOPs.
- **Approximate Capacity Comparison:** `BaselineCNN` (~6k params) < `LeNet-5` (~64k) < `VGG-Mini` (~1.2M) < `ResNet-18` (~11.2M) < `ResNet-34` (~21.3M).
- **Inductive Biases:** Local spatial correlation and translation equivariance hold well on remote-sensing imagery; however, CNNs assume fixed spatial scale per filter and lack native long-range self-attention.
- **Convergence Notes:** BatchNorm + residual skip connections make ResNet optimize cleanly despite 10–100× more parameters than LeNet-5; early activation maps consume the bulk of GPU VRAM.

## 6. Experimental Results & Diagnostic Visualizations

Executed locally on **NVIDIA GeForce GTX 1650 (CUDA 12.1, pure `fp32`)** with `FAST_MODE = True` (stratified 10,000-image split: `7,000 train / 1,500 val / 1,500 test`, `BATCH_SIZE = 64`, `EPOCHS = 6`, `SEED = 42`). Note: data loaded via Hugging Face `blanchon/EuroSAT_RGB` (`madm.dfki.de` timed out), and `ResNet-34` used a `stride=2` stem for 4 GB VRAM efficiency.

| Model | Params | Train Time (s) | Test Accuracy | Test Macro F1 | Test Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `baseline_cnn` | 5,418 | 23.41 | 0.6407 | 0.6200 | 1.0484 |
| `lenet5` | 62,006 | 23.08 | 0.6280 | 0.6161 | 1.0520 |
| `vgg_mini` | 1,945,450 | 55.39 | 0.8273 | 0.8185 | 0.4827 |
| `resnet34_scratch` | 21,282,122 | 131.26 | 0.8220 | 0.8132 | 0.4802 |
| **`resnet18_pretrained`** | **11,181,642** | **52.35** | **0.9680** | **0.9672** | **0.0936** |

### Why Did X Happen?

- **Why did `resnet18_pretrained` crush every scratch model (`96.80%` vs. `82.73%`) in just 52 seconds?** ImageNet pretraining already encoded crisp edge, texture, and geometric filters; it opened Epoch 1 above **93% validation accuracy** and climbed smoothly to **96.8%**, whereas scratch networks spent most of their 6-epoch budget bootstrapping low-level filters from only 7,000 patches.
- **Why did `vgg_mini` slightly edge `resnet34_scratch` (`82.73%` vs. `82.20%`)?** With only 6 epochs and 7,000 training images, `vgg_mini` (1.95M params, Dropout, gentler downsampling) converged more steadily than the much larger 21.3M-param `ResNet-34` (which dipped at Epoch 5 before rebounding to `82.2%`). With `FAST_MODE = False` (20 epochs, 18.9k train images), `ResNet-34` has much more room to pull ahead.
- **Why is `lenet5` (`62.80%`) slightly below the tiny 2-block `baseline_cnn` (`64.07%`)?** `Tanh` + `AvgPool` converges slower than `ReLU` + `MaxPool` over 6 epochs, even with 11× more parameters.
- **Why does the Grad-CAM overlay look like a smooth horizontal gradient?** On a `64×64` input, `resnet18`'s final conv stage (`layer4`) is downsampled to only `2×2` spatially—upsampling a `2×2` attention map across a uniform `Forest` tile yields a coarse gradient. Hooking `layer2` or `layer3` (or upsampling inputs to `128–224 px`) produces sharper spatial localization.

| Plot / Visual | Why We Used It | How to Interpret It | Key Takeaway |
| :--- | :--- | :--- | :--- |
| Sample patch grid per class | Visually verify image clarity, resolution, and label sanity | Distinct textures (water, forest, urban) vs. subtle crop rows reveal task difficulty | Balanced counts (`2,000–3,000`/class); linear features (`Highway`, `River`) and textured urban patches stand out clearly |
| Validation accuracy curves | Compare learning speed and overfitting across architectures | Faster rise and higher plateau reflect better inductive bias & gradient flow | `resnet18_pretrained` starts >92% on Epoch 1; `vgg_mini` & `resnet34_scratch` climb past 82% by Epoch 6; `lenet5`/`baseline` plateau ~63% |
| Normalized confusion matrix | Pinpoint confused land-cover pairs | Off-diagonal mass shows visually ambiguous classes | 0.91–0.99 recall on every class; tiny residuals are physically plausible (`Permanent ↔ Annual Crop`, `Highway ↔ River` at 4%) |
| Params (log) vs. Test Accuracy | Quantify parameter efficiency (accuracy per million params) | Upper-left points deliver strong accuracy with smaller footprint | Transfer learning dominates the Pareto frontier: `resnet18_pretrained` beats `resnet34_scratch` by +14.6 pts with half the params |
| Grad-CAM overlay | Verify model focuses on meaningful spatial regions | Warm (red/yellow) heatmaps should align with target terrain features | Correctly classifies `Forest`; coarse `2×2` `layer4` map highlights the resolution trade-off on 64×64 inputs |

![EDA Diagnostics](./outputs/01_eda.png)

![Evaluation Diagnostics](./outputs/02_eval.png)

## 7. Hyperparameter Guide, Limitations & Production Notes

- **Key Knobs & Trade-Offs:**
  - *Epochs & Learning Rate:* Switch `FAST_MODE = False` (20 epochs) for full convergence; reduce LR for fine-tuning pretrained backbones.
  - *Augmentations:* Stronger color jitter may hurt satellite tasks where absolute spectral hues distinguish `Pasture` vs. `Forest` vs. `AnnualCrop`.
  - *Input Resolution (`64×64` vs. upsampled `224×224`):* Pretrained ImageNet backbones often gain extra accuracy at higher resolution at higher FLOP cost.
- **Limitations & Error Trade-Offs:** Standard RGB discards Sentinel-2's rich multispectral bands (e.g., Near-Infrared / SWIR crucial for vegetation health and crop differentiation).
- **Production Next Steps:** Export best model to TorchScript/ONNX, apply INT8 quantization for edge/aerial inference, or migrate to **EuroSAT-MS (13 bands)** and Vision Transformers / ConvNeXt backbones.

## 8. Interview / Viva Q&A

### Project-Specific Questions

**Q1: Why did we replace ResNet-34's standard `7×7` stride-2 stem and MaxPool with a `3×3` stride-1 conv?**
EuroSAT tiles are only `64×64`. Aggressive early downsampling shrinks feature maps immediately to `16×16` before residual blocks even begin, discarding narrow features like highways and rivers.

**Q2: Why is vertical flipping safe for EuroSAT when it would hurt MNIST or ImageNet?**
Nadir satellite photos lack a canonical orientation; flipping vertically produces another physically valid aerial tile, whereas upside-down digits or animals change label or distribution.

### General Topic Interview Questions

**Q3: Why did VGG exclusively stack `3×3` convolutions instead of `5×5` or `7×7`?**
Three stacked `3×3` layers match a `7×7` receptive field while cutting parameters ($27C^2$ vs. $49C^2$) and introducing three non-linear activations instead of one.

**Q4: Mathematically, how do ResNet skip connections fix vanishing gradients?**
Since $y = F(x) + x$, backpropagation yields $\frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial y}(\frac{\partial F}{\partial x} + 1)$. Even when $\frac{\partial F}{\partial x} \approx 0$, gradients flow directly backward through the $+1$ identity term.

**Q5: Contrast a Basic ResNet block with a Bottleneck block.**
Basic blocks (ResNet-18/34) stack two `3×3` convs. Bottleneck blocks (ResNet-50/101/152) sandwich a `3×3` spatial conv between `1×1` channel-reduce and `1×1` channel-expand layers to control compute at high depth.

**Q6: What is the receptive field and how does it grow?**
It is the region of the input image affecting a given neuron. It grows linearly with kernel size and depth, and exponentially with stride, pooling, or dilated (atrous) convolutions.

**Q7: How does Grad-CAM produce a class-specific heatmap?**
It backpropagates the target class logit to the final conv layer, globally average-pools those spatial gradients into channel weights $\alpha_k^c$, computes $\mathrm{ReLU}(\sum_k \alpha_k^c A^k)$, and upsamples to input size.

**Q8: Max Pooling vs. Average / Global Average Pooling — when is each used?**
`MaxPool` preserves sharp, dominant features (edges, corners) and adds local shift invariance; `AvgPool` smooths responses. `GlobalAveragePooling` collapses each `H×W` map into 1 scalar, cutting heavy dense-head parameters in modern CNNs.

**Q9: Why does BatchNorm struggle at very small batch sizes, and what replaces it?**
With batch sizes of `1–4`, mini-batch mean and variance become noisy approximations of the true distribution, destabilizing training. Use `GroupNorm` or `LayerNorm` in small-batch object detection and segmentation pipelines.

**Q10: Where should BatchNorm sit relative to Convolution and ReLU?**
Historically BN goes right after `Conv` and before `ReLU` so activations are normalized prior to non-linear clipping; in ResNet variants, pre-activation blocks (`BN → ReLU → Conv`) can further clean up residual gradient flow.

**Q11: How do you compute receptive field growth across stacked layers?**
Using $RF_{\text{curr}} = RF_{\text{prev}} + (K - 1) \prod_{i < \text{curr}} S_i$: kernel size adds linearly, while cumulative stride multiplies growth exponentially—allowing deep `3×3` stacks to cover global context efficiently.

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
      <td rowspan="3">Core CNN Ops</td>
      <td>Standard Convolution</td>
      <td>Shared sliding <i>k</i>&times;<i>k</i> filters capturing local motifs with translation equivariance.</td>
    </tr>
    <tr>
      <td>Depthwise Separable (Xception)</td>
      <td>Factorizes spatial filtering per channel + 1&times;1 pointwise mixing to slash FLOPs.</td>
    </tr>
    <tr>
      <td>Pooling / GAP</td>
      <td>Spatial downsampling; Global Average Pooling replaces heavy dense classifier heads.</td>
    </tr>
    <tr>
      <td rowspan="5">Classic Backbones</td>
      <td>LeNet-5</td>
      <td>Pioneer compact CNN using 5&times;5 convs, Tanh, and average pooling.</td>
    </tr>
    <tr>
      <td>AlexNet</td>
      <td>Scaled deep CNN with ReLU, dropout, and GPU data augmentation.</td>
    </tr>
    <tr>
      <td>GoogLeNet (Inception)</td>
      <td>Parallel multi-scale branches (1&times;1, 3&times;3, 5&times;5) concatenated for efficiency.</td>
    </tr>
    <tr>
      <td>VGGNet</td>
      <td>Deep uniform 3&times;3 conv stacks; strong textures but parameter-heavy dense heads.</td>
    </tr>
    <tr>
      <td>ResNet / SENet</td>
      <td>Identity skip connections solve degradation; SE blocks add channel attention.</td>
    </tr>
    <tr>
      <td rowspan="3">Spatial Vision Tasks</td>
      <td>Classification + Localization</td>
      <td>Predicts class logits alongside a 4-value bounding-box regression vector.</td>
    </tr>
    <tr>
      <td>Object Detection (YOLO / FCN)</td>
      <td>Predicts multiple boxes &amp; classes directly across a spatial grid in one pass.</td>
    </tr>
    <tr>
      <td>Semantic Segmentation</td>
      <td>Encoder&ndash;decoder upsampling assigning a class label to every single pixel.</td>
    </tr>
    <tr>
      <td rowspan="2">Explainability &amp; Reuse</td>
      <td>Grad-CAM</td>
      <td>Gradient-weighted activation map highlighting regions supporting a target class.</td>
    </tr>
    <tr>
      <td>Transfer Learning</td>
      <td>Adapting pretrained backbone filters to new domains with fewer labeled samples.</td>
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
*(Local note: install `torchvision` matching your CUDA `torch` build, e.g., `cu121`, so GPU support remains intact.)* In Google Colab, Step 2 auto-installs packages, checks Kaggle credentials if needed, sets `SEED = 42`, selects CUDA, and downloads EuroSAT into `data/raw/`.

### PyTorch ↔ TensorFlow/Keras Quick Reference

| Keras / TensorFlow | PyTorch |
| :--- | :--- |
| Channel-last `(N, H, W, C)` | Channel-first `(N, C, H, W)` |
| `Conv2D(f, k, padding="same")` | `nn.Conv2d(in_c, f, k, padding=k//2)` |
| `GlobalAveragePooling2D` | `nn.AdaptiveAvgPool2d(1)` |
| `keras.applications.ResNet50` | `torchvision.models.resnet18(weights="DEFAULT")` |

### Runtime Outputs

- `outputs/01_eda.png`, `outputs/02_eval.png`, `outputs/metrics.json`, `models/best_cnn.pt`
