import cv2
import numpy as np
import os
from pathlib import Path

IMG_DIR   = os.path.expanduser("~/sparse-depth-inpainting/inputs")
DEPTH_DIR = os.path.expanduser("~/sparse-depth-inpainting/depth")
OUT_DIR   = os.path.expanduser("~/sparse-depth-inpainting/lama_input")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# Calibrated intrinsics (from K matrix, downsampled x4)
# Original K at ~2314x1237:
#   FX=FY=1162.38, CX=1156.83, CY=618.25
# Scaled to your input resolution 1237x822:
#   scale_x = 1237/2314 = 0.5345
#   scale_y = 822/1237  = 0.6645
# ============================================================
FX = 621.3
FY = 772.3
CX = 618.3
CY = 410.8

OFFSETS = [
    ("left",  np.array([-0.05, 0.0, 0.0])),
    ("right", np.array([ 0.05, 0.0, 0.0])),
    ("up",    np.array([0.0, -0.05, 0.0])),
    ("down",  np.array([0.0,  0.05, 0.0])),
]

# Depth conversion: Depth Anything v2 outputs relative inverse depth
# bright (255) = close, dark (0) = far
DEPTH_MIN = 0.5    # meters (closest objects)
DEPTH_MAX = 50.0   # meters (sky / far background)


def depth_anything_to_metric(depth_gray):
    """
    Convert Depth Anything v2 relative inverse depth to metric-like depth.
    bright pixels (255) -> small Z (close)
    dark pixels (0)     -> large Z (far)
    """
    inv_depth = depth_gray.astype(np.float32) / 255.0

    # Z = 1 / (a * inv_depth + b)
    # inv_depth=1 -> Z=DEPTH_MIN, inv_depth=0 -> Z=DEPTH_MAX
    b = 1.0 / DEPTH_MAX
    a = 1.0 / DEPTH_MIN - b

    Z = 1.0 / (a * inv_depth + b)
    return Z


def warp_improved(src_img, depth_gray, t_rel):
    h, w = src_img.shape[:2]

    # Convert depth properly
    Z = depth_anything_to_metric(depth_gray)

    # Create 3D points using calibrated intrinsics
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    X = (u - CX) * Z / FX
    Y = (v - CY) * Z / FY
    pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)

    # Apply translation
    pts_new = pts + t_rel
    Z_new = pts_new[:, 2].clip(min=0.1)
    u_new = (pts_new[:, 0] * FX / Z_new + CX).astype(int)
    v_new = (pts_new[:, 1] * FY / Z_new + CY).astype(int)

    # Initialize output
    warped = np.zeros_like(src_img)
    depth_buffer = np.full((h, w), np.inf, dtype=np.float32)

    # Valid pixel mask
    valid = (u_new >= 0) & (u_new < w) & (v_new >= 0) & (v_new < h)

    # Sort by depth (back to front for proper occlusion)
    valid_idx = np.where(valid)[0]
    depth_order = np.argsort(-Z_new[valid_idx])
    sorted_idx = valid_idx[depth_order]

    # Splatting with depth test
    for idx in sorted_idx:
        y, x = v_new[idx], u_new[idx]
        z = Z_new[idx]
        if z < depth_buffer[y, x]:
            depth_buffer[y, x] = z
            warped[y, x] = src_img.reshape(-1, 3)[idx]

    # Fill small gaps with dilation
    kernel_small = np.ones((3, 3), np.uint8)
    warped_filled = cv2.dilate(warped, kernel_small, iterations=1)

    # Preserve original painted pixels
    painted_mask = (warped.sum(axis=-1) > 0)
    warped_filled[painted_mask] = warped[painted_mask]

    # Detect holes
    hole_mask = (warped_filled.sum(axis=-1) == 0).astype(np.uint8) * 255

    # Dilate holes slightly for boundary artifacts
    kernel_dilate = np.ones((5, 5), np.uint8)
    hole_mask = cv2.dilate(hole_mask, kernel_dilate, iterations=1)

    # Remove small isolated holes
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(hole_mask, connectivity=8)
    min_hole_size = 50
    for label in range(1, num_labels):
        if stats[label, cv2.CC_STAT_AREA] < min_hole_size:
            hole_mask[labels == label] = 0

    return warped_filled, hole_mask


print("Processing images with calibrated intrinsics + fixed depth...")
print(f"Intrinsics: FX={FX}, FY={FY}, CX={CX}, CY={CY}")
print("=" * 60)

img_files = sorted(Path(IMG_DIR).glob("*.*"))

for img_path in img_files:
    depth_path = Path(DEPTH_DIR) / (img_path.stem + ".png")
    if not depth_path.exists():
        print(f"Depth not found for {img_path.name}, skipping.")
        continue

    src = cv2.imread(str(img_path))
    depth = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE)
    depth = cv2.resize(depth, (src.shape[1], src.shape[0]))

    # Print depth stats
    Z = depth_anything_to_metric(depth)
    print(f"\nProcessing: {img_path.name} ({src.shape[1]}x{src.shape[0]})")
    print(f"  Depth range: {Z.min():.2f}m - {Z.max():.2f}m, median: {np.median(Z):.2f}m")

    for name, t in OFFSETS:
        warped, mask = warp_improved(src, depth, t)
        stem = f"{img_path.stem}_{name}"

        hole_ratio = (mask > 0).sum() / mask.size * 100

        cv2.imwrite(str(Path(OUT_DIR) / f"{stem}.png"), warped)
        cv2.imwrite(str(Path(OUT_DIR) / f"{stem}_mask.png"), mask)

        print(f"  {name:6s}: {hole_ratio:5.1f}% holes | {stem}.png")

print("\n" + "=" * 60)
print(f"Done! Output in: {OUT_DIR}")
print("Next: Run LaMa inpainting on these warped images")