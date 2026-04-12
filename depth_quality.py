# depth_quality.py
# Checks whether Depth Anything v2 output looks physically reasonable

import os
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt

base      = os.path.expanduser("~/sparse-depth-inpainting")
# Adjust this to whichever dir the audit confirmed your depths are in:
DEPTH_DIR = os.path.join(base, "depth")

DEPTH_MIN = 0.5
DEPTH_MAX = 50.0

def inv_to_metric(d_gray):
    inv = d_gray.astype(np.float32) / 255.0
    b = 1.0 / DEPTH_MAX
    a = 1.0 / DEPTH_MIN - b
    return 1.0 / (a * inv + b)

depth_files = sorted(Path(DEPTH_DIR).glob("*.png"))
if not depth_files:
    print(f"No depth maps found in {DEPTH_DIR}")
    exit()

fig, axes = plt.subplots(len(depth_files), 3,
                          figsize=(15, 5 * len(depth_files)))
if len(depth_files) == 1:
    axes = [axes]

print(f"{'File':<20} {'RawMin':>7} {'RawMax':>7} {'Z_min(m)':>10} "
      f"{'Z_max(m)':>10} {'Z_med(m)':>10} {'Sky%':>8} {'Close%':>8}")
print("-" * 85)

for ax_row, df in zip(axes, depth_files):
    raw   = np.array(Image.open(df).convert("L"))
    Z     = inv_to_metric(raw)

    sky_pct   = (raw < 30).sum()  / raw.size * 100   # very dark = far = sky
    close_pct = (raw > 220).sum() / raw.size * 100   # very bright = close

    print(f"{df.name:<20} {raw.min():>7} {raw.max():>7} {Z.min():>10.2f} "
          f"{Z.max():>10.2f} {np.median(Z):>10.2f} {sky_pct:>7.1f}% {close_pct:>7.1f}%")

    # Raw grayscale
    ax_row[0].imshow(raw, cmap='gray')
    ax_row[0].set_title(f"{df.name}\nRaw inverse depth (bright=close)")
    ax_row[0].axis('off')

    # Metric depth (jet colormap — blue=far, red=close)
    im = ax_row[1].imshow(Z, cmap='jet', vmin=DEPTH_MIN, vmax=DEPTH_MAX)
    ax_row[1].set_title(f"Metric depth  [{Z.min():.1f}m – {Z.max():.1f}m]")
    ax_row[1].axis('off')
    plt.colorbar(im, ax=ax_row[1], fraction=0.046)

    # Histogram of metric Z values
    ax_row[2].hist(Z.flatten(), bins=80, color='steelblue', edgecolor='none')
    ax_row[2].axvline(DEPTH_MIN, color='red',   linestyle='--', label=f'min {DEPTH_MIN}m')
    ax_row[2].axvline(DEPTH_MAX, color='orange',linestyle='--', label=f'max {DEPTH_MAX}m')
    ax_row[2].set_xlabel("Depth (m)")
    ax_row[2].set_ylabel("Pixel count")
    ax_row[2].set_title("Depth distribution")
    ax_row[2].legend()

plt.tight_layout()
out = os.path.join(base, "results/depth_quality.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=120, bbox_inches='tight')
print(f"\nSaved: {out}")