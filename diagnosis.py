import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

base = os.path.expanduser("~/sparse-depth-inpainting")

def compute_metrics(original, inpainted, mask):
    """Compute numerical metrics only in the masked (inpainted) region"""
    mask_bool = mask > 128
    if mask_bool.sum() == 0:
        return None
    
    orig_region = original[mask_bool].astype(np.float32)
    inp_region = inpainted[mask_bool].astype(np.float32)
    
    mse = np.mean((orig_region - inp_region) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float('inf')
    
    # Structural similarity (simplified)
    mean_orig = orig_region.mean()
    mean_inp = inp_region.mean()
    std_orig = orig_region.std()
    std_inp = inp_region.std()
    covariance = np.mean((orig_region - mean_orig) * (inp_region - mean_inp))
    ssim = (2 * mean_orig * mean_inp + 1e-4) * (2 * covariance + 1e-4) / \
           ((mean_orig**2 + mean_inp**2 + 1e-4) * (std_orig**2 + std_inp**2 + 1e-4))
    
    # Hole fill ratio
    hole_pixels = mask_bool.sum()
    filled_pixels = min(mask_bool.sum(), (inpainted[mask_bool] > 5).sum())
    fill_ratio = filled_pixels / hole_pixels * 100
    fill_ratio = min(fill_ratio, 100.0)
    
    return {
        'MSE': round(float(mse), 2),
        'PSNR (dB)': round(float(psnr), 2),
        'SSIM': round(float(ssim), 4),
        'Hole Fill %': round(float(fill_ratio), 1),
        'Hole Pixels': int(hole_pixels)
    }

results_summary = []

for i in range(1, 7):
    warped_path   = os.path.join(base, f"lama_input/image{i}_left.png")
    mask_path     = os.path.join(base, f"lama_input/image{i}_left_mask.png")
    inpainted_path= os.path.join(base, f"lama_output/image{i}_left_mask.png")
    original_path = os.path.join(base, f"inputs/image{i}.png")

    if not all(os.path.exists(p) for p in [warped_path, mask_path, inpainted_path, original_path]):
        print(f"Skipping image{i} - missing files")
        continue

    original  = np.array(Image.open(original_path).convert("RGB").resize((512, 512)))
    warped    = np.array(Image.open(warped_path).convert("RGB"))
    mask      = np.array(Image.open(mask_path).convert("L"))
    inpainted = np.array(Image.open(inpainted_path).convert("RGB"))

    metrics = compute_metrics(warped, inpainted, mask)
    if metrics:
        metrics['Image'] = f'image{i}'
        results_summary.append(metrics)

    # Visual comparison figure
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f'Image {i} — Warp & Inpaint Diagnosis', fontsize=14, fontweight='bold')

    axes[0].imshow(original);        axes[0].set_title('Original RGB');        axes[0].axis('off')
    axes[1].imshow(warped);          axes[1].set_title('DIBR Warped (holes)'); axes[1].axis('off')
    axes[2].imshow(mask, cmap='gray');axes[2].set_title('Hole Mask');          axes[2].axis('off')
    axes[3].imshow(inpainted);       axes[3].set_title('LaMa Inpainted');      axes[3].axis('off')

    if metrics:
        fig.text(0.5, 0.01,
            f"MSE: {metrics['MSE']}  |  PSNR: {metrics['PSNR (dB)']} dB  |  "
            f"SSIM: {metrics['SSIM']}  |  Hole Fill: {metrics['Hole Fill %']}%  |  "
            f"Hole Pixels: {metrics['Hole Pixels']}",
            ha='center', fontsize=11, color='darkblue',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout()
    out = os.path.join(base, f"results/diagnosis_image{i}.png")
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"Saved diagnosis_image{i}.png")

# Print summary table
print("\n========== PIPELINE DIAGNOSIS SUMMARY ==========")
print(f"{'Image':<10} {'MSE':>8} {'PSNR(dB)':>10} {'SSIM':>8} {'Fill%':>8} {'Hole Px':>10}")
print("-" * 58)
for r in results_summary:
    print(f"{r['Image']:<10} {r['MSE']:>8} {r['PSNR (dB)']:>10} {r['SSIM']:>8} {r['Hole Fill %']:>8} {r['Hole Pixels']:>10}")

print("\nAll diagnosis figures saved to results/")