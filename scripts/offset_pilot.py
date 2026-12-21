"""Pre-registered 2026-12-17 (NOTES): paint-offset pilot on herbal quires A-G. Gate on today's facing pairs; then top non-facing candidates."""
import re, json, math, pathlib, sys
from collections import defaultdict
import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.stats import mannwhitneyu
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
GW, GH = 96, 128
hdr = {}
for line in open(D / "raw/ZL3b-n.txt", encoding="latin-1"):
    m = re.match(r"<(f\w+)>\s+<!(.*)>", line)
    if m: hdr[m.group(1)] = dict(kv.split("=") for kv in m.group(2).replace("$", "").split() if "=" in kv)
scans = {r["i"]: r["file"] for r in json.load(open(D / "scans/index.json"))}
pages = [p for p in json.load(open(R / "site/data/pages.json")) if len(p.get("folios", [])) == 1 and re.fullmatch(r"f\d+[rv]", p["folios"][0])
         and hdr.get(p["folios"][0], {}).get("Q") in list("ABCDEFG")]
def load(i):
    im = Image.open(D / "scans" / scans[i]).convert("RGB"); im = im.resize((im.size[0] // 8, im.size[1] // 8), Image.LANCZOS)
    a = np.asarray(im, float) / 255; br = a.mean(2)
    bright = br > 0.45; lab, n = ndimage.label(ndimage.binary_opening(bright, iterations=2))
    if n == 0: return None
    k = np.argmax(ndimage.sum(bright, lab, range(1, n + 1))) + 1; ys, xs = np.where(lab == k)
    y0, y1 = np.percentile(ys, [1, 99]).astype(int); x0, x1 = np.percentile(xs, [1, 99]).astype(int)
    c = a[y0:y1, x0:x1]
    c = np.asarray(Image.fromarray((c * 255).astype(np.uint8)).resize((GW, GH), Image.BILINEAR), float) / 255
    idx = (c[..., 1] + c[..., 2]) / 2 - c[..., 0]; idx = idx - np.median(idx)
    strong = idx >= np.percentile(idx, 94)
    mask = ~ndimage.binary_dilation(strong, iterations=3)
    faint = np.where(mask, idx, 0.0); faint = np.where(mask, faint - faint[mask].mean(), 0.0)
    return dict(strong=strong.astype(float), faint=faint, mask=mask)
P = {}
for p in pages:
    r = load(p["i"])
    if r: P[p["folios"][0]] = r
fol = sorted(P, key=lambda f: (int(f[1:-1]), f[-1]))
print(len(fol), "pages", flush=True)
def score(A, B):
    """max over shifts of corr(A.faint, mirror(B.strong)) restricted to A's mask"""
    fa = A["faint"]; sb = B["strong"][:, ::-1]; best = -1
    for dy in range(-8, 9):
        for dx in range(-8, 9):
            s = np.roll(np.roll(sb, dy, 0), dx, 1); m = A["mask"]
            x = fa[m]; y = s[m]
            if y.std() == 0: continue
            c = float(np.corrcoef(x, y)[0, 1]); best = max(best, c)
    return best
leafn = lambda f: int(f[1:-1])
facing = set()
for f in fol:
    if f.endswith("v"):
        g = f"f{leafn(f) + 1}r"
        if g in P: facing |= {(f, g), (g, f)}
S = {}
for a in fol:
    for b in fol:
        if a != b: S[(a, b)] = score(P[a], P[b])
fv = np.array([S[k] for k in S if k in facing]); nv = np.array([S[k] for k in S if k not in facing])
auc = mannwhitneyu(fv, nv, alternative="greater").statistic / (len(fv) * len(nv)); p = float(mannwhitneyu(fv, nv, alternative="greater").pvalue)
res = dict(pages=len(fol), facing_pairs=len(fv), nonfacing_pairs=len(nv), auc=float(auc), p=p, gate=bool(auc >= 0.70 and p < 0.01),
           facing_median=float(np.median(fv)), nonfacing_median=float(np.median(nv)), nonfacing_p99=float(np.percentile(nv, 99)))
if res["gate"]:
    mu, sd = nv.mean(), nv.std()
    top = sorted(((v - mu) / sd, k) for k, v in S.items() if k not in facing)[-15:][::-1]
    res["top_nonfacing"] = [dict(a=k[0], b=k[1], z=round(z, 2), score=round(S[k], 3), sheet_a=hdr[k[0]]["Q"] + hdr[k[0]]["B"], sheet_b=hdr[k[1]]["Q"] + hdr[k[1]]["B"]) for z, k in top]
    order = {o["sheet"]: o["pos"] for o in json.load(open(R / "reports/sheet_order.json"))["hand1_herbal"]["order"]}
    dist = lambda a, b: abs(order[hdr[a]["Q"] + hdr[a]["B"]] - order[hdr[b]["Q"] + hdr[b]["B"]]) if all(hdr[x]["Q"] + hdr[x]["B"] in order for x in (a, b)) else None
    dt = [dist(x["a"], x["b"]) for x in res["top_nonfacing"]]; dt = [d for d in dt if d is not None and d > 0]
    dn = [dist(a, b) for (a, b) in S if (a, b) not in facing]; dn = [d for d in dn if d is not None and d > 0]
    if dt: res["H"] = dict(n_top=len(dt), top_median_dist=float(np.median(dt)), all_median_dist=float(np.median(dn)), p=float(mannwhitneyu(dt, dn, alternative="less").pvalue))
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/offset_pilot.json", "w"), indent=1)
