import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

base = os.path.expanduser("~/sparse-depth-inpainting")
os.makedirs(os.path.join(base, "results/compare"), exist_ok=True)

DIRECTIONS = ["left", "right", "up", "down"]

def compute_metrics(warped, inpainted, mask):
    mask_bool = mask > 128
    if mask_bool.sum() == 0:
        return None
    
    warped_region = warped[mask_bool].astype(np.float32)
    inp_region    = inpainted[mask_bool].astype(np.float32)
    
    mse  = np.mean((warped_region - inp_region) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    
    mean_orig  = warped_region.mean()
    mean_inp   = inp_region.mean()
    std_orig   = warped_region.std()
    std_inp    = inp_region.std()
    covariance = np.mean((warped_region - mean_orig) * (inp_region - mean_inp))
    ssim = (2 * mean_orig * mean_inp + 1e-4) * (2 * covariance + 1e-4) / \
           ((mean_orig**2 + mean_inp**2 + 1e-4) * (std_orig**2 + std_inp**2 + 1e-4))
    
    hole_pixels   = mask_bool.sum()
    filled_pixels = min(hole_pixels, (inpainted[mask_bool] > 5).sum())
    fill_ratio    = min(filled_pixels / hole_pixels * 100, 100.0)
    
    return {
        'MSE':         round(float(mse), 2),
        'PSNR (dB)':   round(float(psnr), 2),
        'SSIM':        round(float(ssim), 4),
        'Hole Fill %': round(float(fill_ratio), 1),
        'Hole Pixels': int(hole_pixels)
    }

results_summary = []

for i in range(1, 7):
    original_path = os.path.join(base, f"inputs/image{i}.png")
    if not os.path.exists(original_path):
        print(f"Skipping image{i} - original not found")
        continue

    for direction in DIRECTIONS:
        warped_path    = os.path.join(base, f"lama_input/image{i}_{direction}.png")
        mask_path      = os.path.join(base, f"lama_input/image{i}_{direction}_mask.png")
        inpainted_path = os.path.join(base, f"lama_output/image{i}_{direction}_mask.png")

        if not all(os.path.exists(p) for p in [warped_path, mask_path, inpainted_path]):
            print(f"Skipping image{i}_{direction} - missing files")
            continue

        warped    = np.array(Image.open(warped_path).convert("RGB"))
        mask      = np.array(Image.open(mask_path).convert("L"))
        inpainted = np.array(Image.open(inpainted_path).convert("RGB"))

        h, w     = warped.shape[:2]
        original = np.array(Image.open(original_path).convert("RGB").resize((w, h), Image.LANCZOS))

        if mask.shape[:2]      != (h, w):
            mask      = np.array(Image.fromarray(mask).resize((w, h), Image.NEAREST))
        if inpainted.shape[:2] != (h, w):
            inpainted = np.array(Image.fromarray(inpainted).resize((w, h), Image.LANCZOS))

        metrics = compute_metrics(warped, inpainted, mask)
        if metrics:
            metrics['Image'] = f'image{i}_{direction}'
            results_summary.append(metrics)

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Image {i} ({direction}) — Warp & Inpaint Diagnosis',
                     fontsize=14, fontweight='bold')

        axes[0,0].imshow(original);          axes[0,0].set_title('Original RGB');        axes[0,0].axis('off')
        axes[0,1].imshow(warped);            axes[0,1].set_title('DIBR Warped (holes)'); axes[0,1].axis('off')
        axes[1,0].imshow(mask, cmap='gray'); axes[1,0].set_title('Hole Mask');           axes[1,0].axis('off')
        axes[1,1].imshow(inpainted);         axes[1,1].set_title('LaMa Inpainted');      axes[1,1].axis('off')

        if metrics:
            fig.text(0.5, 0.01,
                f"MSE: {metrics['MSE']}  |  PSNR: {metrics['PSNR (dB)']} dB  |  "
                f"SSIM: {metrics['SSIM']}  |  Hole Fill: {metrics['Hole Fill %']}%  |  "
                f"Hole Pixels: {metrics['Hole Pixels']}",
                ha='center', fontsize=11, color='darkblue',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        plt.tight_layout()
        out = os.path.join(base, f"results/compare/diagnosis_image{i}_{direction}.png")
        plt.savefig(out, dpi=120, bbox_inches='tight')
        plt.close()
        print(f"Saved diagnosis_image{i}_{direction}.png")

# Summary table
print("\n========== PIPELINE DIAGNOSIS SUMMARY ==========")
print(f"{'Image':<18} {'MSE':>8} {'PSNR(dB)':>10} {'SSIM':>8} {'Fill%':>8} {'Hole Px':>10}")
print("-" * 66)
for r in results_summary:
    print(f"{r['Image']:<18} {r['MSE']:>8} {r['PSNR (dB)']:>10} {r['SSIM']:>8} "
          f"{r['Hole Fill %']:>8} {r['Hole Pixels']:>10}")

print("\nAll diagnosis figures saved to results/compare/")