"""
train_taping.py
---------------
Fine-tunes CLIPSeg on Dataset 1 (Drywall-Join-Detect) for prompted segmentation.
Prompt: "segment taping area" / "segment joint tape" / "segment drywall seam"

Usage:
    python train_taping.py

Outputs:
    checkpoints/taping/best_model/   <- best checkpoint (by val mIoU)
    predictions/taping/              <- test-set masks  (PNG, single-channel, {0,255})
    results/taping_metrics.json      <- mIoU, Dice, runtime stats
    results/taping_visuals.png       <- 4-panel visual (orig | GT | pred | overlay)
"""

import os
import gc
import json
import time
import random
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from pycocotools.coco import COCO
from pycocotools import mask as maskUtils

from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
SEED = 42
IMG_SIZE = 352          # CLIPSeg native resolution
BATCH_SIZE = 8          # Increased for better GPU utilisation
EPOCHS = 20
CKPT_EVERY = 5
LR = 5e-5
WEIGHT_DECAY = 1e-4
THRESHOLD = 0.5         # sigmoid threshold for binary mask

# Prompt pool — randomly sampled per sample during training for robustness
PROMPTS = [
    "segment taping area",
    "segment joint tape",
    "segment drywall seam",
    "segment drywall joint",
    "taping area",
    "drywall tape",
]
# Fixed prompt used at inference (primary, matches assignment spec)
INFERENCE_PROMPT = "segment taping area"

# Paths — adjust if your download folder differs
DATASET_ROOT = Path(r"C:\Users\rajat\Desktop\10x\dataset\Drywall_join")
RESULTS_DIR  = Path("results/taping")
CKPT_DIR     = RESULTS_DIR / "checkpoints"
PRED_DIR     = RESULTS_DIR / "predictions"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────
# Reproducibility
# ──────────────────────────────────────────────
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = True    # Faster for fixed-size inputs
    # RTX 30xx (Ampere) — allow TF32 for faster matmul/conv with minimal accuracy loss
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32       = True
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ──────────────────────────────────────────────
# Mask generation from COCO annotations
# ──────────────────────────────────────────────
def build_masks_from_coco(json_path: Path, out_dir: Path):
    """
    Convert COCO polygon annotations → binary PNG masks ({0, 255}).
    Skips if masks already exist.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"COCO annotation not found: {json_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    coco = COCO(str(json_path))

    for img_id in coco.getImgIds():
        info = coco.loadImgs(img_id)[0]
        stem = Path(info["file_name"]).stem
        mask_path = out_dir / f"{stem}.png"

        if mask_path.exists():
            continue  # already generated

        H, W = info["height"], info["width"]
        combined = np.zeros((H, W), dtype=np.uint8)

        ann_ids = coco.getAnnIds(imgIds=img_id)
        for ann in coco.loadAnns(ann_ids):
            segm = ann.get("segmentation")

            if segm and not (isinstance(segm, list) and len(segm) == 0):
                # ── Polygon or RLE segmentation ──────────────────
                try:
                    rle = coco.annToRLE(ann)
                    m   = maskUtils.decode(rle)
                    combined = np.maximum(combined, m)
                except Exception as e:
                    print(f"    [Warning] Skipping invalid segmentation in img {img_id}: {e}")
            else:
                # ── No polygon → fall back to bounding-box region ─
                bbox = ann.get("bbox")  # COCO format: [x, y, w, h]
                if bbox and len(bbox) == 4:
                    x, y, w, h = bbox
                    x1 = max(0, int(x))
                    y1 = max(0, int(y))
                    x2 = min(W, int(x + w))
                    y2 = min(H, int(y + h))
                    if x2 > x1 and y2 > y1:
                        combined[y1:y2, x1:x2] = 1

        Image.fromarray((combined * 255).astype(np.uint8)).save(mask_path)

    print(f"  Masks ready in {out_dir}  ({len(list(out_dir.glob('*.png')))} files)")


# ──────────────────────────────────────────────
# SAM-based mask generation from bounding boxes
# ──────────────────────────────────────────────
def build_masks_with_sam(json_path: Path, out_dir: Path,
                         sam_model_id: str = "facebook/sam-vit-base"):
    """
    For bbox-only COCO datasets, use SAM to generate precise segmentation masks.
    Each bounding box is given to SAM as a prompt; the best-scoring mask is kept.
    Idempotent: a '.sam_done' sentinel records completion so re-runs skip gracefully.
    If old bbox-fill masks exist (no sentinel), they are wiped and regenerated.
    """
    if not json_path.exists():
        raise FileNotFoundError(f"COCO annotation not found: {json_path}")

    # Lazy import — only needed here, avoids startup delay once masks exist
    from transformers import SamModel, SamProcessor

    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / ".sam_done"

    if sentinel.exists():
        n = len(list(out_dir.glob("*.png")))
        print(f"  SAM masks already present ({n} files). Skipping.")
        return

    # Old bbox-fill masks present but no sentinel → wipe & regenerate with SAM
    old = list(out_dir.glob("*.png"))
    if old:
        print(f"  Removing {len(old)} old bbox-fill masks – will regenerate with SAM …")
        for m in old:
            m.unlink()

    print(f"  Loading SAM ({sam_model_id}) … (first run downloads ~375 MB)")
    sam_proc  = SamProcessor.from_pretrained(sam_model_id)
    sam_model = SamModel.from_pretrained(sam_model_id).to(DEVICE)
    sam_model.eval()

    coco    = COCO(str(json_path))
    img_ids = coco.getImgIds()
    img_dir = json_path.parent   # images live alongside the annotation JSON
    counts = {"kept": 0, "total": 0}

    for img_id in tqdm(img_ids, desc="  SAM", ncols=80):
        info      = coco.loadImgs(img_id)[0]
        stem      = Path(info["file_name"]).stem
        mask_path = out_dir / f"{stem}.png"

        img_file = img_dir / Path(info["file_name"]).name
        if not img_file.exists():
            print(f"    [Warning] Image not found: {img_file}")
            continue

        image = Image.open(img_file).convert("RGB")
        W, H  = image.size                          # PIL: (width, height)
        combined = np.zeros((H, W), dtype=np.uint8)

        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns    = coco.loadAnns(ann_ids)

        # Collect boxes in SAM format: [x1, y1, x2, y2]
        boxes = []
        for ann in anns:
            bbox = ann.get("bbox")
            if bbox and len(bbox) == 4:
                x, y, w, h = bbox
                boxes.append([
                    max(0.0, float(x)),
                    max(0.0, float(y)),
                    min(float(W), float(x + w)),
                    min(float(H), float(y + h)),
                ])

        if not boxes:
            Image.fromarray(combined).save(mask_path)
            continue

        inputs = sam_proc(
            images=image,
            input_boxes=[boxes],   # outer list = batch of 1 image
            return_tensors="pt",
        ).to(DEVICE)

        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=(DEVICE.type == "cuda")):
                outputs = sam_model(**inputs)

        # Post-process: list[Tensor(num_boxes, num_candidates, H_orig, W_orig)]
        masks  = sam_proc.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )
        scores = outputs.iou_scores[0].cpu()  # (num_boxes, num_candidates)

        kept_this_img = 0
        for b in range(len(boxes)):
            best = int(scores[b].argmax())
            m    = masks[0][b][best].numpy().astype(np.uint8)
            
            # --- Fix 2 - SAM quality filter ---
            x1, y1, x2, y2 = boxes[b]
            box_area = (x2 - x1) * (y2 - y1)
            mask_area = m.sum()
            ratio = mask_area / (box_area + 1e-6)
            
            if 0.05 < ratio < 0.95:
                combined = np.maximum(combined, m)
                kept_this_img += 1
        
        counts["kept"] += kept_this_img
        counts["total"] += len(boxes)
        # Use 255 for foreground, 0 for background
        Image.fromarray((combined * 255).astype(np.uint8)).save(mask_path)

    print(f"  SAM quality summary: Kept {counts['kept']} / {counts['total']} annotations "
          f"({counts['total'] - counts['kept']} discarded)")

    sentinel.write_text("SAM masks generated by train_tapping.py")
    # ── Free SAM from VRAM before CLIPSeg loads ────────────────────
    del sam_model, sam_proc
    gc.collect()
    torch.cuda.empty_cache()
    print(f"  SAM masks ready → {out_dir}  ({len(list(out_dir.glob('*.png')))} files)")


# ──────────────────────────────────────────────
# Smart mask router (polygon → COCO, bbox-only → SAM)
# ──────────────────────────────────────────────
def build_masks_auto(json_path: Path, out_dir: Path):
    """
    Inspect the COCO JSON and choose the right mask builder:
      - Has polygon segmentations → fast COCO rasteriser
      - Bbox-only                 → SAM (produces precise boundaries)
    """
    if not json_path.exists():
        raise FileNotFoundError(f"COCO annotation not found: {json_path}")

    with open(json_path) as f:
        data = json.load(f)
    sample_anns = data.get("annotations", [])[:50]
    def is_real_polygon(segmentation):
        # --- Fix 1 - Strict polygon check ---
        if not segmentation:
            return False
        if isinstance(segmentation, dict):  # RLE format — real mask
            return True
        if isinstance(segmentation, list):
            if len(segmentation) == 0:
                return False
            # Multiple polygon parts = real annotation
            if len(segmentation) > 1:
                return True
            # Single part: check point count (bbox fill = 4 points = 8 floats)
            pts = segmentation[0]
            # Roboflow fills 4 points = 8 floats. More than 5 points = likely real.
            return len(pts) > 10 
        return False

    has_polygons = any(
        is_real_polygon(a.get("segmentation"))
        for a in sample_anns
    )

    if has_polygons:
        print(f"  Polygon annotations detected → COCO rasteriser")
        build_masks_from_coco(json_path, out_dir)
    else:
        print(f"  Bbox-only annotations detected → SAM")
        build_masks_with_sam(json_path, out_dir)

class DrywallTapingDataset(Dataset):
    def __init__(self, split: str, processor, augment: bool = False):
        """
        split    : 'train' | 'valid' | 'test'
        processor: CLIPSegProcessor
        augment  : random h-flip + brightness jitter (train only)
        """
        self.img_dir  = DATASET_ROOT / split
        self.mask_dir = DATASET_ROOT / split / "masks"
        self.processor = processor
        self.augment   = augment
        self.prompts   = PROMPTS if augment else [INFERENCE_PROMPT]

        if not self.img_dir.exists():
            raise FileNotFoundError(f"Image dir not found: {self.img_dir}")
        if not self.mask_dir.exists():
            raise FileNotFoundError(
                f"Mask dir not found: {self.mask_dir}\n"
                "Run build_masks_from_coco() first."
            )

        self.samples = []
        for img_path in sorted(self.img_dir.glob("*.jpg")):
            mask_path = self.mask_dir / (img_path.stem + ".png")
            if mask_path.exists():
                self.samples.append((img_path, mask_path))

        # --- Fix 4 - Exclude bad-mask samples from DataLoader ---
        valid_samples = []
        excluded_count = 0
        for img_p, mask_p in self.samples:
            mask = np.array(Image.open(mask_p).convert("L"))
            # Mask is stored as {0, 255}
            fg_ratio = (mask > 127).sum() / (mask.size + 1e-6)
            if 0.01 < fg_ratio < 0.98:
                valid_samples.append((img_p, mask_p))
            else:
                excluded_count += 1
        
        self.samples = valid_samples
        if excluded_count > 0:
            print(f"  [{split}] Excluded {excluded_count} samples due to extreme mask ratios (<1% or >98%)")

        if len(self.samples) == 0:
            raise RuntimeError(f"No paired image/mask found in {self.img_dir}")

        print(f"  [{split}] {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path).convert("L")   # grayscale {0,255}

        # Random augmentation (train only)
        if self.augment and random.random() > 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            mask  = mask.transpose(Image.FLIP_LEFT_RIGHT)

        prompt = random.choice(self.prompts)

        # CLIPSegProcessor resizes & normalises the image; we handle mask separately
        inputs = self.processor(
            text=[prompt],
            images=[image],
            return_tensors="pt",
            padding=True,
        )

        # Resize mask to IMG_SIZE and binarise
        mask_resized = mask.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        mask_tensor  = torch.from_numpy(
            np.array(mask_resized, dtype=np.float32) / 255.0  # → {0.0, 1.0}
        )  # (H, W)

        return {
            "pixel_values":     inputs["pixel_values"].squeeze(0),    # (3,352,352)
            "input_ids":        inputs["input_ids"].squeeze(0),
            "attention_mask":   inputs["attention_mask"].squeeze(0),
            "mask":             mask_tensor,                           # (352,352)
            "image_path":       str(img_path),
        }


def collate_fn(batch):
    return {
        "pixel_values":   torch.stack([b["pixel_values"]   for b in batch]),
        "input_ids":      torch.nn.utils.rnn.pad_sequence(
                              [b["input_ids"] for b in batch], batch_first=True),
        "attention_mask": torch.nn.utils.rnn.pad_sequence(
                              [b["attention_mask"] for b in batch], batch_first=True),
        "mask":           torch.stack([b["mask"] for b in batch]),
        "image_path":     [b["image_path"] for b in batch],
    }


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────
def compute_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray):
    """pred_bin, gt_bin: boolean arrays of same shape."""
    inter = (pred_bin & gt_bin).sum()
    union = (pred_bin | gt_bin).sum()
    iou   = inter / union if union > 0 else 1.0
    denom = pred_bin.sum() + gt_bin.sum()
    dice  = 2 * inter / denom if denom > 0 else 1.0
    return float(iou), float(dice)


# ──────────────────────────────────────────────
# Logits shape normaliser (handles CLIPSeg quirk)
# ──────────────────────────────────────────────
def _fix_logits(logits, target_h, target_w):
    """Ensure logits are 4-D (B,1,H,W), upsample to target size, squeeze channel."""
    if logits.dim() == 2:           # (B, H*W) flat
        s = int(round(logits.shape[-1] ** 0.5))
        logits = logits.view(logits.shape[0], 1, s, s)
    elif logits.dim() == 3:         # (B, H', W') — add channel dim
        logits = logits.unsqueeze(1)
    return nn.functional.interpolate(
        logits, size=(target_h, target_w), mode="bilinear", align_corners=False
    ).squeeze(1)                    # (B, H, W)


# ──────────────────────────────────────────────
# Combined Dice + weighted BCE loss
# ──────────────────────────────────────────────
def dice_bce_loss(logits: torch.Tensor, masks: torch.Tensor,
                  pos_weight: float = 10.0, smooth: float = 1.0) -> torch.Tensor:
    """
    Dice loss directly maximises IoU/Dice score.
    BCE handles pixel-level class imbalance (pos_weight > 1 up-weights rare FG pixels).
    Combining both gives faster convergence and better boundary precision.
    """
    bce = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=logits.device)
    )(logits, masks)
    probs = torch.sigmoid(logits)
    p     = probs.view(probs.size(0), -1)   # (B, H*W)
    g     = masks.view(masks.size(0), -1)   # (B, H*W)
    inter = (p * g).sum(dim=1)
    dice  = 1.0 - (2.0 * inter + smooth) / (p.sum(dim=1) + g.sum(dim=1) + smooth)
    return bce + dice.mean()

def train_one_epoch(model, loader, optimizer, scheduler, epoch):
    model.train()
    total_loss = 0.0
    scaler     = torch.cuda.amp.GradScaler()   # FP16 scaler

    for step, batch in enumerate(loader):
        pixel_values   = batch["pixel_values"].to(DEVICE, non_blocking=True)
        input_ids      = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        masks          = batch["mask"].to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast():
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = _fix_logits(outputs.logits, IMG_SIZE, IMG_SIZE)
            loss   = dice_bce_loss(logits, masks)  # Dice + weighted BCE

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

        if (step + 1) % 10 == 0:
            print(f"    step {step+1}/{len(loader)}  loss={loss.item():.4f}")

    scheduler.step()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, processor):
    model.eval()
    all_iou, all_dice = [], []
    total_loss = 0.0

    for batch in loader:
        pixel_values   = batch["pixel_values"].to(DEVICE, non_blocking=True)
        input_ids      = batch["input_ids"].to(DEVICE, non_blocking=True)
        attention_mask = batch["attention_mask"].to(DEVICE, non_blocking=True)
        masks          = batch["mask"].to(DEVICE, non_blocking=True)

        with torch.cuda.amp.autocast():
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = _fix_logits(outputs.logits, IMG_SIZE, IMG_SIZE)
            loss   = dice_bce_loss(logits, masks)  # Dice + weighted BCE

        total_loss += loss.item()

        probs    = torch.sigmoid(logits).cpu().numpy()
        gt_np    = masks.cpu().numpy()
        pred_bin = probs > THRESHOLD
        gt_bin   = gt_np > THRESHOLD

        for i in range(len(batch["mask"])):
            iou, dice = compute_metrics(pred_bin[i], gt_bin[i])
            all_iou.append(iou)
            all_dice.append(dice)

    return (
        total_loss / len(loader),
        float(np.mean(all_iou)),
        float(np.mean(all_dice)),
    )


# ──────────────────────────────────────────────
# Inference: save prediction masks
# ──────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, processor, test_dataset):
    """
    Save prediction masks for every test image.
    Filename format: {image_id}__{prompt_slug}.png
    """
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    model.eval()
    prompt_slug = INFERENCE_PROMPT.replace(" ", "_")

    for img_path, mask_path in test_dataset.samples:
        image = Image.open(img_path).convert("RGB")
        orig_w, orig_h = image.size

        inputs = processor(
            text=[INFERENCE_PROMPT],
            images=[image],
            return_tensors="pt",
            padding=True,
        )
        pixel_values   = inputs["pixel_values"].to(DEVICE)
        input_ids      = inputs["input_ids"].to(DEVICE)
        attention_mask = inputs["attention_mask"].to(DEVICE)

        outputs = model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        logits = _fix_logits(outputs.logits, orig_h, orig_w).squeeze(0)  # (H,W)

        prob = torch.sigmoid(logits).cpu().numpy()
        pred = ((prob > THRESHOLD) * 255).astype(np.uint8)

        stem     = Path(img_path).stem
        out_name = f"{stem}__{prompt_slug}.png"
        Image.fromarray(pred).save(PRED_DIR / out_name)

    print(f"  Saved {len(test_dataset.samples)} prediction masks → {PRED_DIR}")


# ──────────────────────────────────────────────
# Visuals: orig | GT | pred | overlay
# ──────────────────────────────────────────────
def save_visuals(test_dataset, model, processor, n=4):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model.eval()
    indices = random.sample(range(len(test_dataset.samples)), min(n, len(test_dataset.samples)))

    fig, axes = plt.subplots(len(indices), 4, figsize=(16, 4 * len(indices)))
    if len(indices) == 1:
        axes = [axes]

    col_labels = ["Original", "Ground Truth", "Prediction", "Overlay"]

    for row, idx in enumerate(indices):
        img_path, mask_path = test_dataset.samples[idx]
        image = Image.open(img_path).convert("RGB")
        gt    = np.array(Image.open(mask_path).convert("L"))

        inputs = processor(
            text=[INFERENCE_PROMPT], images=[image],
            return_tensors="pt", padding=True,
        )
        orig_h_img, orig_w_img = gt.shape[:2]
        with torch.no_grad():
            outputs = model(
                pixel_values=inputs["pixel_values"].to(DEVICE),
                input_ids=inputs["input_ids"].to(DEVICE),
                attention_mask=inputs["attention_mask"].to(DEVICE),
            )
            logits = _fix_logits(outputs.logits, orig_h_img, orig_w_img).squeeze(0)
        pred = (torch.sigmoid(logits).cpu().numpy() > THRESHOLD).astype(np.uint8) * 255

        # Overlay: green = TP, red = FP, blue = FN
        overlay = np.array(image.resize((orig_w_img, orig_h_img)))
        tp = (pred > 127) & (gt > 127)
        fp = (pred > 127) & (gt < 128)
        fn = (pred < 128) & (gt > 127)
        overlay[tp] = [0, 200, 0]
        overlay[fp] = [200, 0, 0]
        overlay[fn] = [0, 0, 200]

        for col, (img_data, cmap) in enumerate([
            (np.array(image.resize((orig_w_img, orig_h_img))), None),
            (gt, "gray"),
            (pred, "gray"),
            (overlay, None),
        ]):
            ax = axes[row][col]
            ax.imshow(img_data, cmap=cmap)
            ax.axis("off")
            if row == 0:
                ax.set_title(col_labels[col], fontsize=12, fontweight="bold")

    iou, dice = compute_metrics(pred > 127, gt > 127)
    legend_elements = [
        mpatches.Patch(color="green", label="True Positive"),
        mpatches.Patch(color="red",   label="False Positive"),
        mpatches.Patch(color="blue",  label="False Negative"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=10)
    fig.suptitle(f"Drywall Taping Segmentation  |  Prompt: \"{INFERENCE_PROMPT}\"", fontsize=13)
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    out = RESULTS_DIR / "taping_visuals.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Visuals saved → {out}")

def save_debug_masks(dataset, n=3):
    """Save mask_debug.png showing mask overlays for verification."""
    indices = random.sample(range(len(dataset.samples)), min(n, len(dataset.samples)))
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1: axes = [axes]
    
    for i, idx in enumerate(indices):
        img_p, mask_p = dataset.samples[idx]
        img = Image.open(img_p).convert("RGB")
        mask = np.array(Image.open(mask_p).convert("L"))
        
        # Overlay mask in red
        overlay = np.array(img)
        overlay[mask > 127] = [255, 0, 0]
        
        axes[i].imshow(overlay)
        axes[i].set_title(f"Debug: {Path(img_p).name}")
        axes[i].axis("off")
        
    plt.tight_layout()
    plt.savefig("mask_debug.png", dpi=150)
    plt.close()
    print(f"  ✓ Debug masks saved to mask_debug.png")


# ──────────────────────────────────────────────
# Comprehensive checkpoint evaluation report
# ──────────────────────────────────────────────
def save_checkpoint_report(model, processor, val_loader, history,
                           epoch, out_dir, task_name, n_samples=6):
    """
    Generates a full evaluation report at a given checkpoint:
      1. Loss curve (train + val)
      2. Metric curves (mIoU + Dice)
      3. Confusion-matrix heatmap (aggregated over val set)
      4. Probability heatmap for a sample image
      5. Sample predictions grid (orig | GT | prob-map | binary pred | overlay)
    All saved under  out_dir/epoch_{epoch:02d}/
    """
    import warnings
    warnings.filterwarnings("ignore")
    ep_dir = Path(out_dir) / f"epoch_{epoch:02d}"
    ep_dir.mkdir(parents=True, exist_ok=True)

    model.eval()

    # ── 1. Loss curve ──────────────────────────────────────────
    epochs_x  = [h["epoch"]      for h in history]
    tr_losses  = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"]   for h in history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs_x, tr_losses,  marker="o", label="Train Loss",  color="#e74c3c")
    ax.plot(epochs_x, val_losses, marker="s", label="Val Loss",    color="#3498db")
    if epoch > 0:
        ax.axvline(epoch, color="gray", linestyle="--", linewidth=1, label=f"Epoch {epoch}")
    ax.set_xlabel("Epoch"); ax.set_ylabel("BCE Loss")
    ax.set_title(f"{task_name} — Loss Curve (up to epoch {epoch})")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ep_dir / "loss_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── 2. Metric curves ───────────────────────────────────────
    ious  = [h["val_mIoU"] for h in history]
    dices = [h["val_Dice"] for h in history]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs_x, ious,  marker="o", label="Val mIoU",  color="#2ecc71")
    ax.plot(epochs_x, dices, marker="s", label="Val Dice",  color="#9b59b6")
    if epoch > 0:
        ax.axvline(epoch, color="gray", linestyle="--", linewidth=1, label=f"Epoch {epoch}")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Score")
    ax.set_title(f"{task_name} — Validation Metrics (up to epoch {epoch})")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(ep_dir / "metric_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ── 3. Confusion matrix (aggregated over val loader) ───────
    cm = np.zeros((2, 2), dtype=np.int64)
    with torch.no_grad():
        for batch in val_loader:
            logits = _fix_logits(
                model(
                    pixel_values=batch["pixel_values"].to(DEVICE),
                    input_ids=batch["input_ids"].to(DEVICE),
                    attention_mask=batch["attention_mask"].to(DEVICE),
                ).logits,
                IMG_SIZE, IMG_SIZE
            )
            probs  = torch.sigmoid(logits).cpu().numpy()
            gt_np  = batch["mask"].numpy()
            pred_b = (probs.ravel() > THRESHOLD).astype(int)
            gt_b   = (gt_np.ravel() > THRESHOLD).astype(int)
            batch_cm = confusion_matrix(gt_b, pred_b, labels=[0, 1])
            cm += batch_cm

    tn, fp_c, fn_c, tp_c = cm.ravel()
    precision = tp_c / (tp_c + fp_c + 1e-9)
    recall    = tp_c / (tp_c + fn_c + 1e-9)
    f1        = 2 * precision * recall / (precision + recall + 1e-9)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["Pred BG", "Pred FG"],
        yticklabels=["GT BG",   "GT FG"],
    )
    ax.set_title(
        f"{task_name} — Confusion Matrix (epoch {epoch})\n"
        f"Precision={precision:.3f}  Recall={recall:.3f}  F1={f1:.3f}"
    )
    plt.tight_layout()
    plt.savefig(ep_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Write numeric CM summary
    with open(ep_dir / "confusion_matrix.json", "w") as f:
        json.dump({"TP": int(tp_c), "FP": int(fp_c),
                   "FN": int(fn_c), "TN": int(tn),
                   "precision": round(precision, 4),
                   "recall":    round(recall, 4),
                   "F1":        round(f1, 4)}, f, indent=2)

    # ── 4 & 5. Sample predictions + probability heatmap ────────
    samples = val_loader.dataset.samples
    chosen  = random.sample(range(len(samples)), min(n_samples, len(samples)))

    fig, axes = plt.subplots(len(chosen), 5,
                             figsize=(20, 4 * len(chosen)))
    if len(chosen) == 1:
        axes = [axes]
    col_labels = ["Original", "Ground Truth", "Prob Heatmap", "Binary Pred", "Overlay (TP/FP/FN)"]

    with torch.no_grad():
        for row, idx in enumerate(chosen):
            img_path, mask_path = samples[idx]
            image  = Image.open(img_path).convert("RGB")
            gt     = np.array(Image.open(mask_path).convert("L"))
            h_img, w_img = gt.shape[:2]

            inputs = processor(
                text=[INFERENCE_PROMPT], images=[image],
                return_tensors="pt", padding=True,
            )
            logits = _fix_logits(
                model(
                    pixel_values=inputs["pixel_values"].to(DEVICE),
                    input_ids=inputs["input_ids"].to(DEVICE),
                    attention_mask=inputs["attention_mask"].to(DEVICE),
                ).logits,
                h_img, w_img
            ).squeeze(0)

            prob_map = torch.sigmoid(logits).cpu().numpy()  # float [0,1]
            pred_bin = (prob_map > THRESHOLD).astype(np.uint8) * 255

            img_np  = np.array(image.resize((w_img, h_img)))
            overlay = img_np.copy()
            overlay[(pred_bin > 127) & (gt > 127)] = [0, 200, 0]   # TP
            overlay[(pred_bin > 127) & (gt < 128)] = [200, 0, 0]   # FP
            overlay[(pred_bin < 128) & (gt > 127)] = [0, 0, 200]   # FN

            for col, (data, cmap, vmin, vmax) in enumerate([
                (img_np,   None,   None, None),
                (gt,       "gray", 0,    255),
                (prob_map, "hot",  0.0,  1.0),
                (pred_bin, "gray", 0,    255),
                (overlay,  None,   None, None),
            ]):
                ax = axes[row][col]
                im = ax.imshow(data, cmap=cmap,
                               vmin=vmin, vmax=vmax)
                ax.axis("off")
                if row == 0:
                    ax.set_title(col_labels[col], fontsize=10, fontweight="bold")
                if col == 2:  # prob heatmap — add colorbar
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    legend_elements = [
        mpatches.Patch(color="green", label="True Positive"),
        mpatches.Patch(color="red",   label="False Positive"),
        mpatches.Patch(color="blue",  label="False Negative"),
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle(
        f"{task_name} — Sample Predictions (epoch {epoch})",
        fontsize=13, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    plt.savefig(ep_dir / "sample_predictions.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"  📊 Report saved → {ep_dir}")


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=EPOCHS)
    parser.add_argument("--batch_size", type=int,   default=BATCH_SIZE)
    parser.add_argument("--lr",         type=float, default=LR)
    parser.add_argument("--regen_masks", action="store_true", help="Force SAM mask regeneration")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training and only run inference (needs existing checkpoint)")
    args = parser.parse_args()

    # --- Fix 5 - Regen masks flag logic ---
    if args.regen_masks:
        for split in ["train", "valid", "test"]:
            sentinel = DATASET_ROOT / split / "masks" / ".sam_done"
            if sentinel.exists():
                print(f"  Removing {sentinel} to force regeneration...")
                sentinel.unlink()

    set_seed(SEED)
    print(f"\n{'='*60}")
    print(f"  Drywall Taping Segmentation  |  device={DEVICE}  seed={SEED}")
    print(f"{'='*60}\n")

    # ── 1. Generate masks from COCO annotations ──────────────
    print("[1/5] Generating binary masks from COCO annotations …")
    splits = [s for s in ["train", "valid", "test"] if (DATASET_ROOT / s).exists()]
    for split in splits:
        ann_path = DATASET_ROOT / split / "_annotations.coco.json"
        out_dir  = DATASET_ROOT / split / "masks"
        build_masks_auto(ann_path, out_dir)

    # --- Debug check of masks ---
    temp_ds = DrywallTapingDataset("train", None) # No processor needed for debug visuals
    save_debug_masks(temp_ds, n=3)

    # ── 2. Load model & processor ────────────────────────────
    print("\n[2/5] Loading CLIPSeg (CIDAS/clipseg-rd64-refined) …")
    MODEL_ID  = "CIDAS/clipseg-rd64-refined"
    processor = CLIPSegProcessor.from_pretrained(MODEL_ID)
    model     = CLIPSegForImageSegmentation.from_pretrained(MODEL_ID).to(DEVICE)

    # Freeze CLIP backbone, only train decoder/segmentor
    for name, param in model.named_parameters():
        if "clip." in name:
            param.requires_grad = False
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    all_params       = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable_params:,} / {all_params:,} parameters")

    # ── 3. Datasets & loaders ────────────────────────────────
    print("\n[3/5] Building datasets …")
    train_ds = DrywallTapingDataset("train", processor, augment=True)
    val_ds   = DrywallTapingDataset("valid", processor, augment=False)
    
    test_split = "test" if (DATASET_ROOT / "test").exists() else "valid"
    test_ds    = DrywallTapingDataset(test_split,  processor, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True,  collate_fn=collate_fn,
                              num_workers=4, pin_memory=True,
                              persistent_workers=True, prefetch_factor=2)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=2, pin_memory=True,
                              persistent_workers=True, prefetch_factor=2)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size,
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=2, pin_memory=True,
                              persistent_workers=True, prefetch_factor=2)

    # ── 4. Training ──────────────────────────────────────────
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    best_ckpt = CKPT_DIR / "best_model"

    if not args.skip_train:
        print(f"\n[4/5] Training for {args.epochs} epochs …")
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

        best_val_iou = -1.0
        patience = 8
        no_improv = 0
        history      = []
        train_start  = time.time()

        for epoch in range(1, args.epochs + 1):
            ep_start = time.time()
            print(f"\nEpoch {epoch}/{args.epochs}")

            # --- Fix 3 - Linear Warmup (first 3 epochs) ---
            if epoch <= 3:
                warmup_lr = (args.lr / 10) + (args.lr - args.lr / 10) * (epoch / 3)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = warmup_lr
                print(f"  [Warmup] Static LR: {warmup_lr:.2e}")

            train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, epoch)
            val_loss, val_iou, val_dice = evaluate(model, val_loader, processor)
            ep_time = time.time() - ep_start

            print(f"  train_loss={train_loss:.4f}  "
                  f"val_loss={val_loss:.4f}  "
                  f"val_mIoU={val_iou:.4f}  "
                  f"val_Dice={val_dice:.4f}  "
                  f"({ep_time:.0f}s)")

            history.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss":   val_loss,
                "val_mIoU":   val_iou,
                "val_Dice":   val_dice,
            })

            if val_iou > best_val_iou:
                best_val_iou = val_iou
                no_improv = 0
                model.save_pretrained(str(best_ckpt))
                processor.save_pretrained(str(best_ckpt))
                print(f"✓ Best model saved (val_mIoU={val_iou:.4f})")
            else:
                no_improv += 1
                if no_improv >= patience:
                    print(f"\n  [Early Stopping] No improvement for {patience} epochs.")
                    break

            # ── Periodic checkpoint report ─────────────────────
            if epoch % CKPT_EVERY == 0 or epoch == args.epochs:
                ckpt_path = CKPT_DIR / f"epoch_{epoch:02d}"
                model.save_pretrained(str(ckpt_path))
                processor.save_pretrained(str(ckpt_path))
                save_checkpoint_report(
                    model, processor, val_loader, history,
                    epoch, RESULTS_DIR / "checkpoints", "Drywall Taping"
                )

        train_time = time.time() - train_start
        print(f"\nTraining done in {train_time/60:.1f} min")
    else:
        print("\n[4/5] Skipping training (--skip_train)")
        train_time  = 0
        history     = []

    # ── 5. Test evaluation & inference ───────────────────────
    print("\n[5/5] Loading best checkpoint for test evaluation …")
    model     = CLIPSegForImageSegmentation.from_pretrained(str(best_ckpt)).to(DEVICE)
    processor = CLIPSegProcessor.from_pretrained(str(best_ckpt))

    t0 = time.time()
    test_loss, test_iou, test_dice = evaluate(model, test_loader, processor)
    infer_time = (time.time() - t0) / len(test_ds)

    print(f"\n{'='*40}")
    print(f"  TEST RESULTS (prompt: '{INFERENCE_PROMPT}')")
    print(f"  mIoU : {test_iou:.4f}")
    print(f"  Dice : {test_dice:.4f}")
    print(f"  Avg inference time : {infer_time*1000:.1f} ms/image")
    print(f"{'='*40}\n")

    run_inference(model, processor, test_ds)
    save_visuals(test_ds, model, processor)
    # Final comprehensive report
    save_checkpoint_report(
        model, processor, val_loader, history,
        args.epochs, RESULTS_DIR / "checkpoints", "Drywall Taping — FINAL"
    )

    # Save metrics JSON
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "task":             "drywall_taping",
        "prompt":           INFERENCE_PROMPT,
        "seed":             SEED,
        "epochs":           args.epochs,
        "batch_size":       args.batch_size,
        "lr":               args.lr,
        "test_mIoU":        test_iou,
        "test_Dice":        test_dice,
        "train_time_min":   round(train_time / 60, 2),
        "avg_infer_ms":     round(infer_time * 1000, 2),
        "model_id":         "CIDAS/clipseg-rd64-refined",
        "device":           str(DEVICE),
        "history":          history,
    }
    with open(RESULTS_DIR / "taping_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Metrics saved → {RESULTS_DIR / 'taping_metrics.json'}")
    print("\nDone ✓")


if __name__ == "__main__":
    main()