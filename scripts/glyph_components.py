"""Own glyph inventory, step 1: connected ink components of every line image from our own segmentation
(data/ocr/frags). No transliteration labels. Sauvola binarisation; the flat polygon fill is excluded; components smaller than
(0.08 h)^2 or larger than 4 h^2 (drawing intrusions) are dropped (h = line height estimate = median component height x 2).
For each component: 40x40 normalised image (aspect kept), geometry (height/h, width/h, vertical centre offset/h), x-extent.
-> data/glyphs/components.npz"""
import glob, pathlib, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; CONTRAST = 28
def line_components(path, show=False):
    a = np.asarray(Image.open(path).convert("L"), float)
    vals, cnt = np.unique(a.astype(int), return_counts=True); fill = vals[cnt.argmax()]
    valid = np.abs(a - fill) > 0.5; valid = ndi.binary_erosion(valid, iterations=3)
    a2 = a.copy(); a2[~valid] = np.median(a[valid]) if valid.any() else fill
    a2 = ndi.gaussian_filter(a2, 1.2)
    bg = ndi.median_filter(a2, size=(min(61, a.shape[0] // 2 * 2 + 1), 61))
    contrast = bg - a2; noise = 1.4826 * np.median(np.abs(contrast[valid] - np.median(contrast[valid]))) if valid.any() else 5
    hi, lo = max(CONTRAST, 5 * noise), max(CONTRAST * 0.5, 2.5 * noise)
    ink = apply_hysteresis_threshold(np.where(valid, contrast, 0), lo, hi)
    ink = ndi.binary_closing(ink, structure=np.ones((3, 3)))
    lab, n = ndi.label(ink, structure=np.ones((3, 3))); objs = ndi.find_objects(lab)
    if not objs: return []
    sizes = ndi.sum(ink, lab, range(1, n + 1)); h = 0.4 * a.shape[0]          # x-height scale from the line crop height
    ys, xs = np.nonzero(ink); base = float(np.median(ys)) if len(ys) else a.shape[0] / 2
    out = []
    for k, (o, sz) in enumerate(zip(objs, sizes), 1):
        if sz < (0.12 * h) ** 2 or sz > 4 * h * h: continue
        m = (lab[o] == k); hh, ww = m.shape; s = max(hh, ww)
        sq = np.zeros((s, s), np.uint8); sq[(s - hh) // 2:(s - hh) // 2 + hh, (s - ww) // 2:(s - ww) // 2 + ww] = m * 255
        img = np.asarray(Image.fromarray(sq).resize((40, 40), Image.BILINEAR), np.float32) / 255
        yc = (o[0].start + o[0].stop) / 2
        out.append(dict(img=img, geo=(hh / h, ww / h, (yc - base) / h), x0=o[1].start, x1=o[1].stop, h=h))
    return out
if __name__ == "__main__":
    paths = sorted(glob.glob(str(D / "ocr/frags/*.png"))); I, G, L, X = [], [], [], []
    for li, p in enumerate(paths):
        for c in line_components(p):
            I.append(c["img"]); G.append(c["geo"]); L.append(li); X.append((c["x0"], c["x1"], c["h"]))
    (D / "glyphs").mkdir(exist_ok=True)
    np.savez_compressed(D / "glyphs/components.npz", img=np.array(I, np.float32), geo=np.array(G, np.float32), line=np.array(L), x=np.array(X, np.float32),
                        lines=np.array([pathlib.Path(p).stem for p in paths]))
    print(len(I), "components from", len(paths), "lines")
