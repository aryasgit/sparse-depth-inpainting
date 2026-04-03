#!/usr/bin/env python3
"""
Generate depth maps using Depth-Anything-V2
Processes all images in inputs/ and saves depth maps to results/
"""

import os
import torch
import cv2
import numpy as np
from PIL import Image
from pathlib import Path

# Clone and setup Depth-Anything-V2 if not present
def setup_depth_anything():
    if not os.path.exists("Depth-Anything-V2"):
        print("Cloning Depth-Anything-V2...")
        os.system("git clone https://github.com/DepthAnything/Depth-Anything-V2.git")
    
    import sys
    sys.path.insert(0, 'Depth-Anything-V2')
    
    try:
        from depth_anything_v2.dpt import DepthAnythingV2
    except ImportError:
        print("Installing requirements...")
        os.system("pip install -q torch torchvision opencv-python pillow")
    
    from depth_anything_v2.dpt import DepthAnythingV2
    return DepthAnythingV2

def load_model():
    """Load Depth-Anything-V2 model"""
    print("Loading Depth-Anything-V2 model...")
    
    DepthAnythingV2 = setup_depth_anything()
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]}
    }
    
    # Use small model for speed
    encoder = 'vits'
    dataset = 'vkitti'  # or 'hypersim'
    
    model = DepthAnythingV2(**model_configs[encoder])
    
    # Download checkpoint if needed
    checkpoint_path = f'checkpoints/depth_anything_v2_{encoder}.pth'
    if not os.path.exists(checkpoint_path):
        print(f"Downloading {encoder} checkpoint...")
        os.makedirs('checkpoints', exist_ok=True)
        url = f'https://huggingface.co/depth-anything/Depth-Anything-V2-{encoder.upper()}/resolve/main/depth_anything_v2_{encoder}.pth'
        os.system(f'wget {url} -O {checkpoint_path}')
    
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = model.to(device).eval()
    
    print(f"Model loaded on {device}")
    return model, device

def process_image(model, device, img_path, output_path):
    """Generate depth map for a single image"""
    # Read image
    raw_img = cv2.imread(str(img_path))
    if raw_img is None:
        print(f"Error: Could not read {img_path}")
        return False
    
    print(f"Processing {img_path.name}...")
    
    # Inference
    with torch.no_grad():
        depth = model.infer_image(raw_img)
    
    # Normalize to 0-255 for 8-bit PNG
    depth_normalized = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth_uint8 = depth_normalized.astype(np.uint8)
    
    # Save as grayscale PNG
    cv2.imwrite(str(output_path), depth_uint8)
    print(f"✓ Saved depth map: {output_path}")
    
    return True

def main():
    # Setup paths
    base_dir = Path.home() / "sparse-depth-inpainting"
    input_dir = base_dir / "inputs"
    output_dir = base_dir / "results"
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if input directory exists
    if not input_dir.exists():
        print(f"Error: Input directory not found: {input_dir}")
        return
    
    # Get all image files
    image_extensions = {'.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG'}
    image_files = sorted([f for f in input_dir.iterdir() 
                         if f.suffix in image_extensions])
    
    if not image_files:
        print(f"No images found in {input_dir}")
        return
    
    print(f"Found {len(image_files)} images to process")
    print("=" * 60)
    
    # Load model
    model, device = load_model()
    
    # Process each image
    success_count = 0
    for img_path in image_files:
        output_path = output_dir / f"{img_path.stem}.png"
        if process_image(model, device, img_path, output_path):
            success_count += 1
    
    print("=" * 60)
    print(f"✓ Successfully generated {success_count}/{len(image_files)} depth maps")
    print(f"✓ Depth maps saved to: {output_dir}")

if __name__ == "__main__":
    main()