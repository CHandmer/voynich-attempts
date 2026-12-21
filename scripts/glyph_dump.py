"""Dump all glyph crops (any confidence) as 48x48 background-subtracted, contrast-normalised arrays; labels stored for evaluation only.
-> data/glyphs/crops.npz"""
import sys, pathlib, numpy as np
from PIL import Image
from scipy import ndimage as ndi
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import glyph_separability as G
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
def norm(cr):
    a = ndi.gaussian_filter(np.asarray(cr, np.float32), 1.0); bg = np.percentile(a, 80)      # vellum level of the crop
    ink = np.clip(bg - a, 0, None); nz = 1.4826 * np.median(np.abs(ink - np.median(ink))) + 1e-3
    ink = np.clip(ink - 3 * nz, 0, None); hi = np.percentile(ink, 99.5) + 1e-3; ink = np.clip(ink / hi, 0, 1)
    ink = ink * ndi.binary_opening(ink > 0.15, iterations=1)
    h, w = ink.shape; s = (SZ - 4) / max(h, w); im = Image.fromarray((ink * 255).astype(np.uint8)).resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    out = np.zeros((SZ, SZ), np.uint8); out[(SZ - im.size[1]) // 2:(SZ - im.size[1]) // 2 + im.size[1], (SZ - im.size[0]) // 2:(SZ - im.size[0]) // 2 + im.size[0]] = np.asarray(im)
    return out
import os; SZ = int(os.environ.get("GLYPH_SZ", 48)); SUF = "" if SZ == 48 else f"_{SZ}"
if __name__ == "__main__":
    import re
    X, L, C = [], [], []
    for c, ctx, cr in G.glyphs(min_gc=0.0):
        X.append(norm(cr)); L.append(c); C.append(ctx)
    np.savez_compressed(D / f"glyphs/crops{SUF}.npz", x=np.array(X), label=np.array(L), ctx=np.array(C)); print(len(X), "crops")
