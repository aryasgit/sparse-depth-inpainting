import matplotlib.pyplot as plt
from PIL import Image
import os

base = os.path.expanduser("~/sparse-depth-inpainting")

data = [
    ("inputs/image2.jpeg",              "Original RGB"),
    ("results/image2.png",              "Depth Map"),
    ("lama_input/image2_left.png",      "DIBR Warped (holes)"),
    ("lama_output/image2_left_mask.png","LaMa Inpainted"),
]

fig, axes = plt.subplots(1, 4, figsize=(20, 6))
fig.suptitle("Sparse-View Depth & Inpainting Pipeline", fontsize=16, fontweight='bold')

for ax, (path, title) in zip(axes, data):
    img = Image.open(os.path.join(base, path)).convert("RGB")
    ax.imshow(img)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis("off")

plt.tight_layout()
out = os.path.join(base, "results/pipeline_figure.png")
plt.savefig(out, dpi=150, bbox_inches='tight')
print(f"Saved: {out}")
plt.show()