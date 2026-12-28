# 02-CNN — Satellite Land-Use Recognition Benchmark

End-to-end PyTorch computer vision project comparing **Simple CNN → LeNet-5 → VGG-style CNN → ResNet-34 (from scratch) → Pretrained ResNet-18 Transfer Learning** on **EuroSAT** Sentinel-2 satellite imagery, complete with Grad-CAM interpretability.

## Project Overview

- **Goal:** Classify 64×64 RGB Sentinel-2 satellite patches into 10 land-use and land-cover classes (`AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`).
- **Dataset:** **EuroSAT** (`torchvision.datasets.EuroSAT`) — **27,000 RGB images (64×64), 10 balanced classes**.
- **Primary Metrics:** **Test Accuracy**, **Macro F1**, **Parameter Count**, and **Training Time / Inference Throughput**.

## Syllabus Coverage (*Hands-On ML* Ch. 14)

- **Visual cortex & CNN mechanics:** local receptive fields, convolution filters, feature maps, stride/padding, memory requirements, max/average/global average pooling
- **Classic & modern architectures:** **LeNet-5**, **AlexNet**, **GoogLeNet (Inception)**, **VGGNet**, **ResNet-34** (implemented from scratch!), **Xception** (depthwise separable convs), **SENet** (squeeze-and-excitation channel attention)
- **Beyond classification:** pretrained transfer learning & fine-tuning, classification + localization heads, object detection intuition (sliding windows / FCN / **YOLO**), semantic segmentation (upsampling / skip connections), and **Grad-CAM** saliency maps

### PyTorch ↔ TensorFlow/Keras Concept Map

| Keras / TensorFlow | PyTorch Equivalent |
| :--- | :--- |
| `Conv2D(filters, k, padding="same")` | `nn.Conv2d(in_c, out_c, k, padding=k//2)` |
| `MaxPooling2D` / `GlobalAveragePooling2D` | `nn.MaxPool2d` / `nn.AdaptiveAvgPool2d(1)` |
| `ImageDataGenerator` / Keras preprocessing layers | `torchvision.transforms.v2` / `transforms.Compose` |
| `keras.applications.ResNet50(weights="imagenet")` | `torchvision.models.resnet18(weights="DEFAULT")` |
| Channel-last `(N, H, W, C)` | Channel-first `(N, C, H, W)` |

## Repository Layout

Strictly **notebook-only and self-contained**: `.gitignore`, `requirements.txt`, `README.md`, `walkthrough.ipynb`.

## Quickstart

```bash
pip install -r requirements.txt
jupyter lab walkthrough.ipynb
```
In Google Colab, Step 2 automatically installs dependencies, selects CUDA if available, and downloads EuroSAT into `data/raw/`.

## Expected Outputs (after running)

- `outputs/01_eda.png` — sample grid per class + class distribution + RGB channel histograms
- `outputs/02_eval.png` — validation curves, confusion matrix, parameter-vs-accuracy chart & Grad-CAM overlays
- `outputs/metrics.json` — quantitative comparison across all CNN architectures
- `models/best_cnn.pt` — checkpoint of the top-performing model
