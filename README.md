# 🏗️ Drywall Vision AI

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-11.8+-76B900?logo=nvidia&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

**An end-to-end computer vision pipeline for automated drywall inspection.**  
Uses the Segment Anything Model (SAM) for ground-truth generation and CLIPSeg for text-prompted semantic segmentation of drywall taping and concrete cracks.

</div>

---

## 📖 Project Overview

Drywall inspection is a critical quality-assurance step in construction. Traditionally, this requires skilled inspectors to visually assess every wall — a slow, expensive, and inconsistent process. **Drywall Vision AI** automates this process using state-of-the-art vision-language models.

This project solves **two inspection tasks simultaneously**:

| Task | What it detects | Mask Source | Tech |
|------|----------------|-------------|------|
| 🧱 **Taping Segmentation** | Joint tape, compound, seam areas | SAM-generated (bbox → polygon) | CLIPSeg |
| 🔍 **Crack Detection** | Hairline and structural cracks | Ground-truth COCO polygons | CLIPSeg |

### Key Innovation: SAM as a Pseudo-Label Generator

Most construction datasets only provide **bounding boxes** (e.g., from Roboflow export), not pixel-accurate masks. This pipeline solves that problem by using Meta's **Segment Anything Model (SAM)** to automatically generate high-quality segmentation masks from bounding-box annotations — bridges the gap between cheap annotations and expensive masks, without any manual work.

---

## 🏆 Final Results

Trained for **20 epochs** on an **NVIDIA RTX 3060 Laptop GPU (6GB VRAM)** in ~62 minutes total.

| Task | Test mIoU | Test Dice | Train Time | Inference Speed |
|------|:---------:|:---------:|:----------:|:---------------:|
| 🧱 **Tapping** | **0.3109** | **0.4532** | 8.5 min | 5.3 img/s |
| 🔍 **Cracks** | **0.3852** | **0.5214** | 48.7 min | 21.0 img/s |

> Starting mIoU for Tapping before this pipeline was **0.03**. This represents a **10x improvement** achieved by fixing the mask generation strategy.

---

## 🏛️ Architecture

```
Input Image + Text Prompt
        │
        ▼
┌─────────────────────────────┐
│   CLIPSeg (clipseg-rd64)    │
│  ┌─────────┐  ┌──────────┐  │
│  │ CLIP    │  │ Decoder  │  │
│  │ Encoder │→ │ (FiLM)   │  │
│  │ (frozen)│  └──────────┘  │
│  └─────────┘        │       │
└─────────────────────│───────┘
                       ▼
              Segmentation Logits
                       │
                    Sigmoid
                       │
              Binary Mask (0/1)
```

### Ground-Truth Generation (Tapping Dataset)

```
COCO Annotation (bbox only)
        │
        ▼
┌──────────────────────┐
│   SAM (ViT-B/16)     │
│  Box Prompt → Mask   │
│  Quality Filter:     │
│  0.05 < area < 0.95  │
└──────────────────────┘
        │
        ▼
Pseudo-mask (saved as PNG)
        │
        ▼
CLIPSeg Training Dataset
```

---

## 📂 Project Structure

```
drywall-vision-ai/
├── train_tapping.py          # Taping segmentation training script
├── train_cracks.py           # Crack detection training script
├── main.py                   # Orchestrator: runs both + generates report
├── requirements.txt          # Python dependencies
├── .gitignore
│
└── results/
    ├── taping/
    │   ├── taping_metrics.json     # Final metrics JSON
    │   └── taping_visuals.png      # Visual predictions (4-panel)
    ├── cracks/
    │   ├── cracks_metrics.json
    │   └── cracks_visuals.png
    └── main_reports/
        ├── REPORT.md               # Full auto-generated training report
        └── plots/                  # Loss curves, metric charts, comparisons
```

> **Note**: The `dataset/` folder and model checkpoints are excluded from the repo (too large). See [Dataset Setup](#-dataset-setup) below.

---

## ⚙️ Features

- **Dual-task pipeline**: Taping and Crack detection trained and evaluated in one command
- **Automatic SAM mask generation**: Handles bbox-only datasets without manual annotation
- **SAM quality filtering**: Discards noisy masks using a mask-to-box area ratio guard (0.05–0.95)
- **Smart polygon detection**: Ignores Roboflow's degenerate 4-point "polygons" (bbox fills) and correctly triggers SAM
- **Data pruning**: Removes samples with broken/empty masks from the DataLoader automatically
- **Combined loss function**: Dice + weighted BCE (`pos_weight=10` for taping, `=5` for cracks)
- **Advanced scheduling**: 3-epoch linear warmup → CosineAnnealingLR
- **Early stopping**: Stops if `val_mIoU` doesn't improve for 8 consecutive epochs
- **FP16 AMP training**: Maximises GPU utilisation within 6GB VRAM
- **Auto-generated report**: A comprehensive `REPORT.md` with all metrics, curves, and analysis

---

## 🛠️ Setup

### 1. Prerequisites

- Python 3.10+
- CUDA-capable GPU (6GB+ VRAM recommended, tested on RTX 3060 Laptop)
- Anaconda or virtualenv

### 2. Create Environment

```bash
conda create -n drywall-ai python=3.10 -y
conda activate drywall-ai
```

### 3. Install PyTorch (CUDA)

```bash
# For CUDA 11.8 (adjust for your CUDA version)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Install SAM

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

---

## 📦 Dataset Setup

This project expects datasets in **COCO format** (JSON annotations + images).

### Folder Structure Expected

```
dataset/
├── Taping/
│   ├── train/
│   │   ├── *.jpg
│   │   └── _annotations.coco.json
│   ├── valid/
│   │   ├── *.jpg
│   │   └── _annotations.coco.json
│   └── test/
│       ├── *.jpg
│       └── _annotations.coco.json
│
└── Cracks/
    ├── train/
    ├── valid/
    └── test/
```

### Downloading from Roboflow (Optional)

If you are using a Roboflow dataset, export it in **COCO JSON** format and place it in the corresponding folders above. The pipeline will automatically detect if it's a bbox-only dataset and invoke SAM for mask generation.

---

## 🚀 Running the Pipeline

### Full Pipeline (Recommended)

Runs both tasks sequentially and generates a comprehensive report:

```bash
python main.py
```

**Options:**

| Flag | Description |
|------|-------------|
| `--regen_masks` | Force SAM to regenerate all masks (use on first run, or if you updated the dataset) |
| `--report-only` | Skip training, just regenerate the `REPORT.md` from existing JSON files |

**Example first-time run:**
```bash
python main.py --regen_masks
```

**Subsequent runs** (masks already generated):
```bash
python main.py
```

### Train a Single Task

```bash
# Taping only
python train_tapping.py

# Cracks only
python train_cracks.py

# With options
python train_tapping.py --epochs 30 --lr 5e-5 --regen_masks
python train_cracks.py --epochs 20 --batch_size 4
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 20 | Number of training epochs |
| `--batch_size` | 8 | Batch size (reduce to 4 if OOM) |
| `--lr` | 5e-5 (taping) / 3e-6 (cracks) | Learning rate |
| `--skip_train` | False | Skip training and run inference on existing checkpoint |
| `--regen_masks` | False | Force SAM mask regeneration |

---

## 📊 Outputs

After a full run, you'll find:

| File | Description |
|------|-------------|
| `results/main_reports/REPORT.md` | Full training report with all metrics and analysis |
| `results/main_reports/plots/` | Loss curves, mIoU trends, comparison bar charts |
| `results/taping/taping_visuals.png` | 4-panel visualization: Original, GT, Prediction, Overlay (TP/FP/FN) |
| `results/cracks/cracks_visuals.png` | Same for crack detection |
| `results/taping/taping_metrics.json` | Raw metrics in machine-readable JSON |
| `results/cracks/cracks_metrics.json` | Same for cracks |
| `results/taping/predictions/` | All predicted masks for the taping test set |
| `results/cracks/predictions/` | All predicted masks for the crack test set |
| `mask_debug.png` | Overlay of 3 SAM training samples (for visual verification) |

---

## 🔍 How It Works (Deep Dive)

### Step 1: Mask Generation (`build_masks_auto`)

The pipeline first checks whether the dataset has **real polygon annotations** or just bbox fills. It applies the following classification logic:

- If `segmentation` is an **RLE dict** → Real mask ✅
- If `segmentation` has **multiple polygon parts** → Real mask ✅  
- If the single polygon has **>10 coordinate points** → Real mask ✅
- If it has **exactly 8 floats** (4 corners) → Roboflow bbox fill → SAM required ⚠️

### Step 2: SAM Prompting

For bbox-only datasets, SAM is called with the bounding box as a prompt. The best mask from the 3 SAM candidates is selected by IoU score. Then a quality filter is applied:

```
0.05 < (mask_pixels / box_area) < 0.95
```

Masks outside this range are discarded (too empty or too full).

### Step 3: Data Filtering

Before training, every mask is scanned:
```
0.01 < foreground_ratio < 0.98
```
Samples with nearly empty or nearly full masks are excluded from the DataLoader.

### Step 4: CLIPSeg Training

CLIPSeg is a vision-language model that takes both an **image** and a **text prompt** to produce a segmentation map. The CLIP encoder is **frozen** (only the segmentation decoder is fine-tuned) to preserve the rich text-image alignment while adapting to drywall-specific patterns.

**Loss**: `Dice Loss + Weighted BCE Loss`  
**Schedule**: 3-epoch linear warmup → CosineAnnealingLR  
**Precision**: FP16 AMP for VRAM efficiency

---

## 🖥️ Hardware Tested On

| Component | Spec |
|-----------|------|
| GPU | NVIDIA GeForce RTX 3060 Laptop (6GB VRAM) |
| CUDA | 12.1 |
| PyTorch | 2.5.1+cu121 |
| Python | 3.11.15 |
| OS | Windows 10 |

> The pipeline is designed to run within **6GB VRAM** using FP16, batch_size=8, and sequential execution (no multi-GPU needed).

---

## 📈 Training Insights

### Tapping Model

The model starts training on SAM pseudo-labels. The first 3 epochs are a warmup phase where LR ramps from `5e-6` to `5e-5`. Convergence happens around **Epoch 16** with a final `val_mIoU = 0.311`.

| Epoch | val_mIoU |
|------:|:--------:|
| 1 | 0.042 |
| 5 | 0.234 |
| 10 | 0.292 |
| 16 ⭐ | **0.311** |
| 20 | 0.308 |

### Crack Model

This model converges much faster due to high-quality polygon ground truth. Plateau onset is around **Epoch 12**.

| Epoch | val_mIoU |
|------:|:--------:|
| 1 | 0.325 |
| 5 | 0.375 |
| 12 | 0.383 |
| 20 ⭐ | **0.385** |

---

## 🤝 Contributing

Pull requests are welcome! If you want to improve this project, here are some areas to contribute to:

- [ ] Add a real-time video inference script
- [ ] Support SAM 2 for better mask quality
- [ ] Add a Gradio/Streamlit web demo
- [ ] Implement post-processing (morphological cleanup of masks)
- [ ] Add support for more defect types (water damage, nail pops, bubbling)

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [CLIPSeg](https://github.com/timojl/clipseg) — Vision-language segmentation model by Tim Lüddecke & Alexander Ecker
- [Segment Anything](https://github.com/facebookresearch/segment-anything) — Promptable segmentation by Meta AI
- [Roboflow](https://roboflow.com/) — Dataset annotation and export platform
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — Model hosting and processor implementations

---

<div align="center">

Made with ❤️ for the construction industry

**[View Training Report](results/main_reports/REPORT.md)** | **[GitHub](https://github.com/RxjxtNN/drywall-vision-ai)**

</div>
