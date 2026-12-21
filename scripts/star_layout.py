"""Pre-registered 2026-11-20 (NOTES): star spacing on f68r1/f68r2 vs real-sky windows (Yale BSC, labelled external). -> data/out_star_layout.json"""
import json, re, math, pathlib, numpy as np
from scipy.spatial import ConvexHull, cKDTree
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
raw = json.load(open(D / "ext/f68r_stars_raw.json"))
# regions in full-res pixels (thumb coords x4); exclusions: sun/moon faces, text block, page bottom
PANELS = {"f68r1": (240, 680, 2400, 2600), "f68r2": (2520, 800, 4440, 2560)}
EXCL = [(1000, 600, 1440, 840), (960, 2480, 1440, 2800), (3380, 820, 3640, 1120), (3240, 2440, 3720, 2800)]
def inside(x, y, b): return b[0] <= x <= b[2] and b[1] <= y <= b[3]
def CE(pts):
    pts = np.asarray(pts); hull = ConvexHull(pts); A = hull.volume; n = len(pts)
    d, _ = cKDTree(pts).query(pts, k=2); return float(d[:, 1].mean() / (0.5 * math.sqrt(A / n)))
def parse(a, hms):
    s = 1 if not a.startswith("-") else -1; v = [float(x) for x in re.findall(r"[\d.]+", a)]
    return (v[0] + v[1] / 60 + v[2] / 3600) * 15 if hms else s * (v[0] + v[1] / 60 + v[2] / 3600)
B = json.load(open(D / "ext/bsc/bsc5.json")); cat = []
for r in B:
    try: cat.append((math.radians(parse(r["RA"], True)), math.radians(parse(r["Dec"], False)), float(r["V"])))
    except Exception: pass
cat = np.array(cat); xyz = np.c_[np.cos(cat[:, 1]) * np.cos(cat[:, 0]), np.cos(cat[:, 1]) * np.sin(cat[:, 0]), np.sin(cat[:, 1])]; order = np.argsort(cat[:, 2])
def sky_R(n, rho, rng):
    while True:
        v = rng.normal(size=3); v /= np.linalg.norm(v); cosang = xyz @ v; sel = [i for i in order if cosang[i] > math.cos(math.radians(rho))][:n]
        if len(sel) < n: continue
        e1 = np.cross(v, [0, 0, 1]); e1 /= np.linalg.norm(e1); e2 = np.cross(v, e1); P = xyz[sel]
        return CE(np.c_[(P @ e1) / (P @ v), (P @ e2) / (P @ v)])
if __name__ == "__main__":
    rng = np.random.default_rng(0); out = {}
    for name, box in PANELS.items():
        pts = [(x, y) for x, y, s in raw if inside(x, y, box) and not any(inside(x, y, e) for e in EXCL)]
        r = CE(pts); out[name] = dict(n=len(pts), R=r, pts=pts)
        for rho in (15, 25, 40):
            null = np.array([sky_R(len(pts), rho, rng) for _ in range(5000)])
            out[name][f"sky_rho{rho}"] = dict(mean=float(null.mean()), p99=float(np.percentile(null, 99)), max=float(null.max()), frac_ge=float((null >= r).mean()))
            print(f"{name}: n={len(pts)} R={r:.2f} | sky rho {rho}: mean {null.mean():.2f}, 99th pct {np.percentile(null, 99):.2f}, max {null.max():.2f}, share >= page {(null >= r).mean():.4f}", flush=True)
    json.dump(out, open(D / "out_star_layout.json", "w"), indent=1)
