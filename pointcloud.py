import open3d as o3d
import numpy as np
from PIL import Image
import os

img = Image.open(os.path.expanduser("~/sparse-depth-inpainting/inputs/image1.jpeg")).convert("RGB")
depth = Image.open(os.path.expanduser("~/sparse-depth-inpainting/results/image1.png")).convert("L")

# Match sizes
depth = depth.resize((512, 512), Image.LANCZOS)
img = img.resize((512, 512), Image.LANCZOS)

img = np.array(img)
depth = np.array(depth)

h, w = depth.shape
FX, FY = 800.0, 800.0
CX, CY = w / 2, h / 2

depth_f = depth.astype(np.float32) / 255.0 * 5.0

u, v = np.meshgrid(np.arange(w), np.arange(h))
Z = depth_f
X = (u - CX) * Z / FX
Y = (v - CY) * Z / FY

pts = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
colors = img.reshape(-1, 3) / 255.0

mask = Z.reshape(-1) > 0.1
pts = pts[mask]
colors = colors[mask]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts)
pcd.colors = o3d.utility.Vector3dVector(colors)

o3d.io.write_point_cloud(os.path.expanduser("~/sparse-depth-inpainting/results/pointcloud.ply"), pcd)
print("Saved pointcloud.ply")

o3d.visualization.draw_geometries([pcd], window_name="Sparse View Point Cloud")