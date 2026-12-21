"""Own-OCR reading of the ring labels on f67r1 (sun diagram, radial sector labels) and f67r2 (moon diagram, outer red labels) by polar unwrapping.
-> data/out_67r_labels.json and data/labels/67r/*.png"""
import sys, json, math, pathlib, numpy as np
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUT = D / "labels/67r"; OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / "scripts")); from unwrap_ring import unwrap; import rotated_text as RT
from kraken.tasks import RecognitionTaskModel, SegmentationTaskModel
from kraken.configs import RecognitionInferenceConfig, SegmentationInferenceConfig
rec_m = RecognitionTaskModel.load_model(str(D / "ocr/models/v1/best_0.9517.safetensors")); seg_m = SegmentationTaskModel.load_model()
rcfg = RecognitionInferenceConfig(accelerator="gpu", device=[0]); scfg = SegmentationInferenceConfig(accelerator="gpu", device=[0])
im = Image.open(D / "scans/120_67r.jpg").convert("RGB"); A = np.asarray(im).astype(float)
def read(strip, min_len=25, chunk=1600, over=300):
    """segment+recognise in overlapping chunks (shared GPU); a line is kept by the chunk in which its centre is farthest from the edges"""
    out = []; W = strip.size[0]
    for c0 in range(0, W, chunk - over):
        c1 = min(W, c0 + chunk)
        for o in read1(strip.crop((c0, 0, c1, strip.size[1])), min_len):
            m = (o["x0"] + o["x1"]) / 2
            if (c0 > 0 and m < over / 2) or (c1 < W and m > (c1 - c0) - over / 2): continue
            o["x0"] += c0; o["x1"] += c0; out.append(o)
        if c1 == W: break
    return sorted(out, key=lambda o: o["x0"])
def read1(strip, min_len):
    sm0 = strip.resize((strip.size[0] // 2, strip.size[1] // 2), Image.LANCZOS)
    pad = (sm0.size[0] * 2 // 3 - sm0.size[1]) // 2          # pad to a ~3:2 page so the segmenter's fixed-height resize stays small
    bgc = tuple(int(v) for v in np.median(np.asarray(sm0).reshape(-1, 3), 0))
    sm = Image.new("RGB", (sm0.size[0], sm0.size[1] + 2 * pad), bgc); sm.paste(sm0, (0, pad))
    seg = seg_m.predict(RT.enhance(sm), scfg); keep = []
    for ln in seg.lines:
        b = np.array(ln.baseline, float); dx, dy = b[-1] - b[0]
        if abs(math.degrees(math.atan2(dy, dx))) <= 20 and np.hypot(dx, dy) >= min_len: keep.append(ln)
    seg.lines = keep; out = []
    for ln, rc in zip(keep, rec_m.predict(sm, seg, rcfg)):
        xs = [p[0] * 2 for p in ln.boundary]; ys = [(p[1] - pad) * 2 for p in ln.boundary]
        out.append(dict(x0=min(xs), x1=max(xs), y0=min(ys), y1=max(ys), text=rc.prediction.strip()))
    return sorted(out, key=lambda o: o["x0"])
def redness(cr):
    a = np.asarray(cr, float).reshape(-1, 3); g = a.mean(1); ink = a[g < np.percentile(g, 12)]; return float((ink[:, 0] - ink[:, 1]).mean())
from kraken.containers import Segmentation, BBoxLine
def rec_boxes(img, boxes):
    seg = Segmentation(type="bbox", imagename="x", text_direction="horizontal-lr", script_detection=False,
                       lines=[BBoxLine(id=f"l{k}", bbox=tuple(int(v) for v in b)) for k, b in enumerate(boxes)])
    return [r.prediction.strip() for r in rec_m.predict(img, seg, rcfg)]
def red_boxes(S, n_labels, thr=35, gap=45, minw=40):
    """red-ink columns -> word runs -> labels by splitting at the n_labels largest gaps (counted on the page); each box cropped to its red rows"""
    from scipy import ndimage as ndi
    a = np.asarray(S, float); m = ((a[..., 0] - a[..., 1]) > thr) & (a.mean(2) < 170); m = ndi.binary_opening(m, iterations=1)
    xs = np.where(m.sum(0) > 1)[0]; runs = [r for r in np.split(xs, np.where(np.diff(xs) > gap)[0] + 1) if r[-1] - r[0] >= minw]
    W = S.size[0]; gaps = [(runs[(k + 1) % len(runs)][0] - runs[k][-1]) % W for k in range(len(runs))]
    cut = sorted(np.argsort(gaps)[-n_labels:])          # label k ends after run cut[k]
    groups = [runs[cut[k - 1] + 1: cut[k] + 1] if k else runs[cut[-1] + 1:] + runs[: cut[0] + 1] for k in range(len(cut))]
    boxes = []
    for g in groups:
        if not g: continue
        x0, x1 = g[0][0], g[-1][-1]
        if x1 < x0: continue                              # wraps the strip seam; strip start is chosen in a gap so this should not happen
        rows = m[:, x0:x1 + 1].sum(1); ys = np.where(rows > 0.12 * rows.max())[0]; y0, y1 = ys.min(), ys.max(); h = y1 - y0
        boxes.append([float(x0 - 15), float(max(0, y0 - 0.3 * h)), float(x1 + 15), float(min(S.size[1], y1 + 0.3 * h))])
    return boxes
def red_boxes_deg(S, groups, start, n, thr=50):
    from scipy import ndimage as ndi
    a = np.asarray(S, float); m = ((a[..., 0] - a[..., 1]) > thr) & (a.mean(2) < 160); m = ndi.binary_opening(m, iterations=1); out = []
    for d0, d1 in groups:
        x0, x1 = int((d0 - start) * n / 360), int((d1 - start) * n / 360); rows = m[:, x0:x1].sum(1); ys = np.where(rows > 0.1 * rows.max())[0]
        y0, y1 = ys.min(), ys.max(); h = y1 - y0; out.append([float(x0 - 15), float(max(0, y0 - 0.3 * h)), float(x1 + 15), float(min(S.size[1], y1 + 0.3 * h))])
    return out
res = {}
cx, cy, r0, r1, start = 3689, 1397, 940, 1280, -20
S = unwrap(im, cx, cy, r0, r1, start=start); n = S.size[0]; S.save(OUT / "r2_ring.png")
# the 12 outer red labels: angular ranges grouped BY HAND from the unwrapped strip (data/labels/67r/r2_ring.png) using the red-ink word runs
# (r-g > 50); the text in each box is read by our recogniser only
GROUPS = [(-15, 3), (12, 36), (46, 67), (76, 86), (99, 127), (138, 149.5), (163.5, 178.5), (192, 214), (222, 246), (250.5, 271), (275, 294.5), (302.5, 330)]
B = red_boxes_deg(S, GROUPS, start, n); T = rec_boxes(S, B); rows = []
for b, t in zip(B, T):
    deg = (start + (b[0] + b[2]) / 2 * 360 / n) % 360; fn = f"r2_{len(rows):02d}.png"; S.crop(tuple(int(v) for v in b)).save(OUT / fn)
    rows.append(dict(deg=float(deg), box=[float(v) for v in b], text=t, img=str(OUT / fn))); print(f"r2 {deg:6.1f} w{b[2]-b[0]:4.0f}  {t}")
res["f67r2_outer_red"] = rows
json.dump(res, open(D / "out_67r_labels.json", "w"), indent=1)
# f67r1: 12 radial sector labels. Unwrap (start -15 deg so no label straddles the seam); label columns located BY HAND on the strip
# (data/labels/67r/r1_ring.png); each column is turned horizontal both ways and read by our recogniser; keep the higher bigram log-likelihood.
cx, cy, r0, r1, start = 1300, 1850, 480, 900, -15
S1 = unwrap(im, cx, cy, r0, r1, start=start); n1 = S1.size[0]; S1.save(OUT / "r1_ring.png")
COLS = [4320, 330, 630, 1000, 1360, 1705, 2145, 2485, 2845, 3210, 3570, 3950]   # x on the start=0 strip
rows = []
for k, x in enumerate(COLS):
    xc = (x + (-start) * n1 / 360) % n1; cr = S1.crop((int(xc - 85), 0, int(xc + 85), 420))
    both = []
    for ang in (90, -90):
        h = cr.rotate(ang, expand=True); t = rec_boxes(h, [[0, 0, h.size[0], h.size[1]]])[0]; both.append((t, RT.ll(t), ang, h))
    # upright choice: higher bigram log-likelihood, with a short (<4 glyph) reading never beating a longer one (short garbage scores well)
    # one orientation for the whole ring (rot 90: glyph tops toward the diagram's centre side after unwrapping), checked by eye on all 12 crops;
    # a per-label likelihood choice flipped short labels wrongly, so it is not used
    best = both[0]
    print("   alt", both[1][2], both[1][0])
    fn = f"r1_{k:02d}.png"; best[3].save(OUT / fn); deg = (x * 360 / 4335) % 360
    rows.append(dict(deg=float(deg), text=best[0], ll=best[1], rot=best[2], img=str(OUT / fn))); print(f"r1 {deg:6.1f} rot{best[2]:4d} ll{best[1]:6.2f}  {best[0]}")
res["f67r1_sector"] = rows
json.dump(res, open(D / "out_67r_labels.json", "w"), indent=1)
