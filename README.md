# satellite-land-use-cnn-transfer-learning

A deep learning benchmark on EuroSAT satellite imagery comparing a Custom CNN trained from scratch against ResNet18 Transfer Learning with Global Average Pooling (GAP).

## Project Overview

This project evaluates two distinct computer vision paradigms for multi-class remote sensing image classification across 10 land-use and land-cover categories:

1. **Custom 4-Block CNN:** Trained end-to-end from scratch with Batch Normalization, ReLU activations, Max Pooling, and Global Average Pooling.
2. **Transfer Learning (ResNet18):** Leverages ImageNet-pretrained convolutional feature extractors with frozen backbone weights, paired with Global Average Pooling and a custom linear classification head.

> **Academic Integrity Note:** Developed as part of the **BITS Pilani WILP M.Tech (AIML) — Deep Neural Networks (AIMLCZG511)** coursework. Please keep forks or derivatives private during active grading windows.

## Dataset Summary

* **Dataset:** [EuroSAT RGB Satellite Image Dataset](https://github.com/phelber/EuroSAT) (Sentinel-2 satellite imagery via `torchvision.datasets.EuroSAT`)
* **Classes (10):** `AnnualCrop`, `Forest`, `HerbaceousVegetation`, `Highway`, `Industrial`, `Pasture`, `PermanentCrop`, `Residential`, `River`, `SeaLake`
* **Sample Distribution:** Balanced subset of **500 images per class** (**5,000 images total**; `min: 500, max: 500, avg: 500`)
* **Preprocessing:** Resized to $128 \times 128 \times 3$, augmented with random horizontal flips on the training split, and normalized using standard ImageNet channel statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$)
* **Train / Test Split:** Stratified **90 / 10** split (`4,500` training images / `500` test images)

## Model Architectures

Both models strictly enforce **Global Average Pooling (`nn.AdaptiveAvgPool2d(1)`)** in place of traditional `Flatten + Dense` layers to collapse spatial feature maps directly into channel descriptors, drastically cutting parameter counts and improving generalization.

### 1. Custom CNN

* **Backbone:** 4 sequential blocks of `Conv2d (3×3, padding=1) → BatchNorm2d → ReLU → MaxPool2d (2×2)` with channel progression $3 \rightarrow 32 \rightarrow 64 \rightarrow 128 \rightarrow 256$
* **Pooling & Head:** `AdaptiveAvgPool2d(1) → Linear(256, 10)`
* **Optimizer & Loss:** Adam ($\text{lr} = 0.002$), Cross-Entropy Loss, 8 epochs

### 2. Transfer Learning (ResNet18)

* **Backbone:** Pre-trained `ResNet18` (`IMAGENET1K_V1` weights) with all convolutional and batch-norm layers frozen (`requires_grad = False`)
* **Pooling & Head:** `AdaptiveAvgPool2d(1) → Linear(512, 10)`
* **Optimizer & Loss:** Adam ($\text{lr} = 0.003$ on trainable head parameters only), Cross-Entropy Loss, 5 epochs

## Evaluation & Key Findings

Both models are evaluated on the held-out test set across four macro-averaged classification metrics alongside convergence behavior and computational efficiency:

* **Primary Metric:** Overall **Accuracy** (selected due to the strictly balanced 500-samples-per-class distribution)
* **Secondary Metrics:** Macro-averaged **Precision**, **Recall**, and **F1-Score**
* **Key Takeaways:**
  * Pre-trained ImageNet filters enable ResNet18 to converge significantly faster within fewer epochs while training only the lightweight linear classification head.
  * Global Average Pooling prevents dense-layer parameter bottlenecks in both architectures while maintaining strong generalization on unseen satellite tiles.

## Repository Structure

```text
satellite-land-use-cnn-transfer-learning/
├── 2026CT05146_cnn_assignment.ipynb   # Complete executable Jupyter Notebook with EDA, models, plots & JSON summary
└── README.md                          # Project documentation
```

## Quickstart & Execution

1. **Open in Google Colab** (recommended with **T4 GPU** enabled via `Runtime → Change runtime type`) or a local Jupyter environment with PyTorch installed:

   ```bash
   pip install torch torchvision scikit-learn matplotlib seaborn pandas numpy pillow
   ```

2. **Run All Cells:** Execute `Runtime → Restart session and run all` (or `Kernel → Restart & Run All` in Jupyter) to download the EuroSAT dataset automatically, train both networks, generate comparative visualizations, and output the structured JSON results summary.
