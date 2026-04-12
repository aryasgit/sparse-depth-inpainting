# pipeline_audit.py
# Checks every stage for file presence, shape consistency, and path correctness

import os
import numpy as np
from PIL import Image
from pathlib import Path

base = os.path.expanduser("~/sparse-depth-inpainting")

dirs = {
    "inputs":      os.path.join(base, "inputs"),
    "depth":       os.path.join(base, "depth"),
    "results":     os.path.join(base, "results"),
    "lama_input":  os.path.join(base, "lama_input"),
    "lama_output": os.path.join(base, "lama_output"),
}

print("=" * 65)
print("STAGE 0 — Directory existence")
print("=" * 65)
for name, path in dirs.items():
    exists = os.path.isdir(path)
    count  = len(list(Path(path).glob("*.png"))) if exists else 0
    status = "✓" if exists else "✗ MISSING"
    print(f"  {status}  {name:<15} ({count} .png files)  →  {path}")

print("\n" + "=" * 65)
print("STAGE 1 — Input images")
print("=" * 65)
input_stems = []
for f in sorted(Path(dirs["inputs"]).glob("*.*")):
    if f.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        img = np.array(Image.open(f))
        print(f"  {f.name:<20}  shape={img.shape}  dtype={img.dtype}")
        input_stems.append(f.stem)

print("\n" + "=" * 65)
print("STAGE 2 — Depth maps (checking BOTH possible locations)")
print("=" * 65)
for stem in input_stems:
    for d_dir, label in [(dirs["depth"], "depth/"), (dirs["results"], "results/")]:
        p = os.path.join(d_dir, stem + ".png")
        if os.path.exists(p):
            d = np.array(Image.open(p).convert("L"))
            print(f"  ✓ [{label}] {stem}.png  shape={d.shape}  "
                  f"min={d.min()}  max={d.max()}  mean={d.mean():.1f}")
        else:
            print(f"  ✗ [{label}] {stem}.png  NOT FOUND")

print("\n" + "=" * 65)
print("STAGE 3 — LaMa inputs (warped images + masks)")
print("=" * 65)
directions = ["left", "right", "up", "down"]
for stem in input_stems:
    for d in directions:
        wp = os.path.join(dirs["lama_input"], f"{stem}_{d}.png")
        mp = os.path.join(dirs["lama_input"], f"{stem}_{d}_mask.png")
        w_ok = os.path.exists(wp)
        m_ok = os.path.exists(mp)
        if w_ok and m_ok:
            warped = np.array(Image.open(wp))
            mask   = np.array(Image.open(mp).convert("L"))
            hole_pct = (mask > 0).sum() / mask.size * 100
            shape_match = warped.shape[:2] == mask.shape[:2]
            sm = "✓" if shape_match else "✗ SHAPE MISMATCH"
            print(f"  ✓ {stem}_{d:<6}  warped={warped.shape}  "
                  f"mask={mask.shape}  holes={hole_pct:.1f}%  shapes:{sm}")
        else:
            missing = []
            if not w_ok: missing.append("warped")
            if not m_ok: missing.append("mask")
            print(f"  ✗ {stem}_{d:<6}  MISSING: {', '.join(missing)}")

print("\n" + "=" * 65)
print("STAGE 4 — LaMa outputs")
print("=" * 65)
for stem in input_stems:
    for d in directions:
        mp  = os.path.join(dirs["lama_input"],  f"{stem}_{d}_mask.png")
        op  = os.path.join(dirs["lama_output"], f"{stem}_{d}_mask.png")
        inp = os.path.join(dirs["lama_input"],  f"{stem}_{d}.png")
        if os.path.exists(op):
            out    = np.array(Image.open(op).convert("RGB"))
            warped = np.array(Image.open(inp).convert("RGB")) if os.path.exists(inp) else None
            shape_ok = warped is not None and out.shape == warped.shape
            sm = "✓" if shape_ok else "✗ SHAPE MISMATCH vs warped"
            print(f"  ✓ {stem}_{d}_mask.png  shape={out.shape}  {sm}")
        else:
            print(f"  ✗ {stem}_{d}_mask.png  NOT FOUND (LaMa not run yet?)")

print("\n" + "=" * 65)
print("AUDIT COMPLETE")
print("=" * 65)