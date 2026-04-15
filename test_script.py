# verify_masks.py
import numpy as np
from pathlib import Path
from PIL import Image

root = Path(r"C:\Users\rajat\Desktop\10x\dataset\Drywall_join")
for split in ["train", "valid"]:
    mask_dir = root / split / "masks"
    masks = list(mask_dir.glob("*.png"))
    all_zero = sum(1 for p in masks if np.array(Image.open(p)).max() == 0)
    has_content = sum(1 for p in masks if np.array(Image.open(p)).max() > 0)
    print(f"[{split}]  total={len(masks)}  all-zero={all_zero}  has-content={has_content}")