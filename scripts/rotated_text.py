"""Own-OCR text at any orientation: rotate the scan in 30-degree steps, run kraken baseline segmentation on each rotation, keep lines that are
near-horizontal there and not already found, recognise both upright and flipped, keep the reading with the higher glyph-bigram log-likelihood
under our own OCR corpus, map boxes back to page coordinates. -> data/ocr/rotated/<canvas>.json [{poly, text, angle, ll, ll_flip}]"""
import sys, json, math, pathlib, glob
import numpy as np
from collections import Counter
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUT = D / "ocr/rotated"; OUT.mkdir(parents=True, exist_ok=True)
Image.MAX_IMAGE_PIXELS = None
own = json.load(open(D / "ocr/own_transcription.json")); meta = json.load(open(D / "ocr/frags/_meta.json"))
txt = [" " + t.replace(".", " ") + " " for rows in own.values() for _, t in rows]
uni = Counter(c for t in txt for c in t); big = Counter(p for t in txt for p in zip(t, t[1:])); V = len(uni) + 1
def ll(s):
    s = " " + s.replace(".", " ") + " "
    if len(s) < 4: return -99.0
    return float(np.mean([math.log((big[(a, b)] + 0.1) / (uni[a] + 0.1 * V)) for a, b in zip(s, s[1:])]))
def rot_pts(pts, ang, W, H, Wr, Hr):
    """map points from the rotated image (PIL rotate expand=True by +ang degrees, counter-clockwise) back to the original"""
    a = math.radians(ang); c, s = math.cos(a), math.sin(a); out = []
    for x, y in pts:
        x0, y0 = x - Wr / 2, y - Hr / 2
        out.append((c * x0 - s * y0 + W / 2, s * x0 + c * y0 + H / 2))
    return out
def enhance(im):
    from scipy import ndimage as ndi
    a = np.asarray(im.convert("L"), float); bg = ndi.grey_closing(a[::2, ::2], size=(15, 15)); bg = np.kron(bg, np.ones((2, 2)))[: a.shape[0], : a.shape[1]]
    d = np.clip(bg - a, 0, None); x = 255 - np.clip(d / max(np.percentile(d, 99.5), 1) * 255, 0, 255)
    return Image.fromarray(x.astype(np.uint8)).convert("RGB")
LL_MIN = float(np.percentile([ll(t) for t in txt if len(t.strip()) >= 3], 10))
def main(canvases, step=30):
    from kraken.tasks import RecognitionTaskModel, SegmentationTaskModel
    from kraken.configs import RecognitionInferenceConfig, SegmentationInferenceConfig
    rec_m = RecognitionTaskModel.load_model(str(D / "ocr/models/v1/best_0.9517.safetensors")); seg_m = SegmentationTaskModel.load_model()
    rcfg = RecognitionInferenceConfig(accelerator="gpu", device=[0]); scfg = SegmentationInferenceConfig(accelerator="gpu", device=[0])
    for ci in canvases:
        path = sorted(glob.glob(str(D / f"scans/{ci:03d}_*.jpg")))[0]; im = Image.open(path).convert("RGB"); W, H = im.size
        sc = 0.5; small = im.resize((int(W * sc), int(H * sc)), Image.LANCZOS)
        enh = enhance(small)   # segmentation runs on a background-subtracted, contrast-stretched copy (faint zodiac ink); recognition on the original
        known = [np.array(v["bbox"], float) for k, v in meta.items() if k.startswith(f"{ci:03d}_")]
        found = []
        for ang in range(0, 360, step):
            r = small.rotate(ang, expand=True, fillcolor=(0, 0, 0)); Wr, Hr = r.size
            seg = seg_m.predict(enh.rotate(ang, expand=True, fillcolor=(255, 255, 255)), scfg)
            keep = []
            for ln in seg.lines:
                b = np.array(ln.baseline, float); dx, dy = b[-1] - b[0]
                if abs(math.degrees(math.atan2(dy, dx))) > 15 or np.hypot(dx, dy) < 25: continue
                keep.append(ln)
            if not keep: continue
            seg.lines = keep
            recs = list(rec_m.predict(r, seg, rcfg))
            for ln, rec in zip(keep, recs):
                poly = rot_pts(ln.boundary, ang, small.size[0], small.size[1], Wr, Hr); poly = [(x / sc, y / sc) for x, y in poly]
                xs, ys = [p[0] for p in poly], [p[1] for p in poly]; bb = np.array([min(xs), min(ys), max(xs), max(ys)])
                if any((min(bb[2], k[2]) - max(bb[0], k[0])) > 0.5 * (bb[2] - bb[0]) and (min(bb[3], k[3]) - max(bb[1], k[1])) > 0.5 * (bb[3] - bb[1]) for k in known): continue
                found.append(dict(angle=ang, poly=poly, bbox=bb.tolist(), text=rec.prediction.strip(), ll=ll(rec.prediction.strip()),
                                  bl=[(x, y) for x, y in ln.baseline], blb=ln.boundary))
            # flipped readings: same lines seen upside down = same lines in the 180-rotated image
        # dedupe across rotations: overlapping boxes -> keep the best log-likelihood (this also picks upright vs flipped, since the flipped copy of a line
        # is found again at ang+180 as an upside-down horizontal line)
        found.sort(key=lambda f: -f["ll"]); kept = []
        for f in found:
            b = np.array(f["bbox"])
            def iou(a, c):
                iw = max(0, min(a[2], c[2]) - max(a[0], c[0])); ih = max(0, min(a[3], c[3]) - max(a[1], c[1])); i = iw * ih
                return i / ((a[2] - a[0]) * (a[3] - a[1]) + (c[2] - c[0]) * (c[3] - c[1]) - i + 1e-9)
            if all(iou(b, np.array(k["bbox"])) < 0.3 for k in kept) and f["text"] and f["ll"] >= LL_MIN: kept.append(f)
        for k in kept: k.pop("bl", None); k.pop("blb", None)
        json.dump(kept, open(OUT / f"{ci:03d}.json", "w"))
        print(ci, "LL_MIN", round(LL_MIN, 2), len(found), "raw ->", len(kept), "new lines;", "ll median", round(float(np.median([k["ll"] for k in kept])), 2) if kept else None, flush=True)
if __name__ == "__main__":
    main([int(x) for x in sys.argv[1].split(",")])
