import numpy as np
from PIL import Image
import os

depth_dir = os.path.expanduser("~/sparse-depth-inpainting/results")
mask_dir = os.path.expanduser("~/sparse-depth-inpainting/results/masks")
os.makedirs(mask_dir, exist_ok=True)

for fname in sorted(os.listdir(depth_dir)):
    if not fname.endswith(".png"):
        continue

    depth = np.array(Image.open(os.path.join(depth_dir, fname)).convert("L"))

    # Simulate sparse view holes - mask out two regions as would happen
    # when projecting a sparse point cloud (missing geometry = holes)
    mask = np.zeros_like(depth, dtype=np.uint8)
    h, w = depth.shape

    # Simulate missing regions from sparse view projection
    mask[h//4 : h//3, w//4 : w//3] = 255
    mask[h//2 : 2*h//3, 2*w//3 : 3*w//4] = 255

    Image.fromarray(mask).save(os.path.join(mask_dir, fname.replace(".png", "_mask.png")))
    print(f"Created mask for {fname}")

print("Done. Masks saved to results/masks/")