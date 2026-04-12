# warp_quality.py
# Per-direction hole analysis + side-by-side warp vs original

import os
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

base       = os.path.expanduser("~/sparse-depth-inpainting")
INPUT_DIR  = os.path.join(base, "inputs")
LAMA_IN    = os.path.join(base, "lama_input")
DIRECTIONS = ["left", "right", "up", "down"]

input_files = sorted(f for f in Path(INPUT_DIR).glob("*.*")
                     if f.suffix.lower() in {".png", ".jpg", ".jpeg"})

print(f"{'Image':<10} {'Dir':<6} {'Hole%':>7} {'BlackPx':>9} "
      f"{'Clustered':>10}  {'Status'}")
print("-" * 60)

for img_path in input_files:
    stem = img_path.stem
    fig, axes = plt.subplots(len(DIRECTIONS), 3,
                              figsize=(15, 5 * len(DIRECTIONS)))
    fig.suptitle(f"Warp quality — {stem}", fontsize=14, fontweight='bold')

    original = np.array(Image.open(img_path).convert("RGB"))

    for row, direction in enumerate(DIRECTIONS):
        warped_p = os.path.join(LAMA_IN, f"{stem}_{direction}.png")
        mask_p   = os.path.join(LAMA_IN, f"{stem}_{direction}_mask.png")

        if not (os.path.exists(warped_p) and os.path.exists(mask_p)):
            print(f"  {stem:<10} {direction:<6}  MISSING")
            for c in range(3):
                axes[row][c].axis('off')
            continue

        warped = np.array(Image.open(warped_p).convert("RGB"))
        mask   = np.array(Image.open(mask_p).convert("L"))

        hole_pct  = (mask > 0).sum() / mask.size * 100
        black_px  = (warped.sum(axis=-1) == 0).sum()

        # Check if holes are clustered (expected) vs scattered (bad warping)
        from cv2 import connectedComponentsWithStats, CC_STAT_AREA
        import cv2
        num_labels, _, stats, _ = connectedComponentsWithStats(mask, connectivity=8)
        if num_labels > 1:
            areas      = stats[1:, CC_STAT_AREA]
            largest    = areas.max()
            # "clustered" = top component holds >50% of hole area
            clustered  = largest / (mask > 0).sum() > 0.5
        else:
            clustered = False

        status = "OK" if hole_pct < 40 else "HIGH HOLES"
        print(f"  {stem:<10} {direction:<6} {hole_pct:>6.1f}% {black_px:>9} "
              f"{'yes' if clustered else 'no':>10}  {status}")

        h, w   = warped.shape[:2]
        orig_r = np.array(Image.fromarray(original).resize((w, h), Image.LANCZOS))

        axes[row][0].imshow(orig_r)
        axes[row][0].set_title(f"Original")
        axes[row][0].axis('off')

        axes[row][1].imshow(warped)
        axes[row][1].set_title(f"Warped ({direction})  —  {hole_pct:.1f}% holes")
        axes[row][1].axis('off')

        overlay = orig_r.copy()
        overlay[mask > 0] = [255, 0, 0]   # red = hole region
        axes[row][2].imshow(overlay)
        axes[row][2].set_title("Hole overlay (red)")
        axes[row][2].axis('off')

    plt.tight_layout()
    out = os.path.join(base, f"results/warp_quality_{stem}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"  → Saved warp_quality_{stem}.png")

print("\nDone.")