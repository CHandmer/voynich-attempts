"""Polar-unwrap an annulus of a scan into a straight strip (x = clockwise angle from 12 o'clock, y = radius, outer edge at top), so text written
around a ring with its tops facing outward becomes ordinary horizontal text for our recogniser."""
import math, numpy as np
from PIL import Image
from scipy import ndimage as ndi
Image.MAX_IMAGE_PIXELS = None
def unwrap(im, cx, cy, r0, r1, px_per_deg=None, start=0.0):
    a = np.asarray(im.convert("RGB"), float); rm = (r0 + r1) / 2
    n = int(2 * math.pi * rm) if px_per_deg is None else int(360 * px_per_deg); h = int(r1 - r0)
    th = np.radians(start + np.arange(n) * 360.0 / n); rr = r1 - np.arange(h)
    T, Rr = np.meshgrid(th, rr); X = cx + Rr * np.sin(T); Y = cy - Rr * np.cos(T)
    out = np.stack([ndi.map_coordinates(a[..., c], [Y, X], order=1, mode="nearest") for c in range(3)], -1)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))
def to_page(x, y, n, cx, cy, r1, start=0.0):
    t = math.radians(start + x * 360.0 / n); r = r1 - y; return cx + r * math.sin(t), cy - r * math.cos(t)
