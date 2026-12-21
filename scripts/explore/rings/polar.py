import sys, numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates
src, cx, cy, r0, r1, a0, W, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
im = np.asarray(Image.open(src).convert("RGB"), dtype=np.float32)
th = np.radians(a0) + np.linspace(0, 2*np.pi, W, endpoint=False)   # clockwise on screen (y down)
r = np.arange(r1, r0, -1)                                            # top row = outer radius
X = cx + r[:, None]*np.cos(th)[None]; Y = cy + r[:, None]*np.sin(th)[None]
o = np.stack([map_coordinates(im[..., c], [Y, X], order=1) for c in range(3)], -1)
Image.fromarray(o.clip(0, 255).astype(np.uint8)).save(out, quality=90)
