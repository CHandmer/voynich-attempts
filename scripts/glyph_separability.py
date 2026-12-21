"""Pre-registered (NOTES.md): are EVA's disputed distinctions visible in the ink? -> data/out_glyph_separability.json"""
import glob, pathlib, re, json, random
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OFFSET = 23
def background(a, kh, kw=41):
    """vellum background: grey closing (max then min filter, removes dark strokes) on the GPU, then a 9x9 mean. Replaces the
    41x41 median filter of run 2 (same purpose; ~100x faster)."""
    import torch, torch.nn.functional as F
    t = torch.tensor(a, dtype=torch.float32, device="cuda")[None, None]
    ph, pw = kh // 2, kw // 2
    d = F.max_pool2d(F.pad(t, (pw, pw, ph, ph), mode="replicate"), (kh, kw), 1)
    c = -F.max_pool2d(F.pad(-d, (pw, pw, ph, ph), mode="replicate"), (kh, kw), 1)
    c = F.avg_pool2d(F.pad(c, (4, 4, 4, 4), mode="replicate"), 9, 1)
    return c[0, 0].cpu().numpy()
def glyphs(min_gc=0.99, neighbours=False):
    """yield (label, context_label, crop) for every glyph with GC >= 0.99. Windows: vertical = the line's ink band (rows whose ink
    exceeds 15% of the max row ink, +-15%); horizontal = fixed width 0.9 x band height, re-centred on the ink centroid near the
    CTC position (the raw CTC peaks are offset). context_label marks the c/s that start ch/sh."""
    from scipy import ndimage as ndi
    for x in sorted(glob.glob(str(D / "glyphs/alto/*.xml"))):
        t = open(x).read(); st = pathlib.Path(x).stem
        G = []                       # glyphs and word spaces in reading order; spaces are ALTO <SP> elements (fixed 2026-11-18: they were missed)
        for m in re.finditer(r'<Glyph [^>]*CONTENT="([^"]*)" HPOS="(\d+)"[^>]*GC="([\d.]+)"|<SP [^>]*HPOS="(\d+)"', t):
            if m.group(4) is not None:
                if G and G[-1][0] != " ": G.append((" ", int(m.group(4)) - OFFSET, 1.0))
            else: G.append((m.group(1), int(m.group(2)), float(m.group(3))))
        if len(G) < 3: continue
        im = Image.open(D / f"ocr/frags/{st}.png").convert("L"); a = np.asarray(im, float); H, W = a.shape
        vals, cnt = np.unique(a.astype(int), return_counts=True); fill = vals[cnt.argmax()]; valid = np.abs(a - fill) > 0.5
        a2 = a.copy(); a2[~valid] = np.median(a[valid]) if valid.any() else fill
        ink = np.clip(background(a2, min(41, H // 2 * 2 + 1)) - a2 - 20, 0, None) * valid
        rows = ink.sum(1); ok = np.where(rows > 0.15 * rows.max())[0] if rows.max() > 0 else []
        if len(ok) < 4: continue
        y0, y1 = ok.min(), ok.max(); bh = y1 - y0; y0 = max(0, int(y0 - 0.15 * bh)); y1 = min(H, int(y1 + 0.15 * bh)); bh = y1 - y0
        pos = [g[1] + OFFSET for g in G]      # CTC peaks sit ~23 px left of the glyph centre (measured on gallows, IQR 16-29)
        for i, (c, p0, gc) in enumerate(G):
            if gc < min_gc or c == " ": continue
            p = pos[i]; l = (pos[i - 1] + p) / 2 if i else p - 18; r = (p + pos[i + 1]) / 2 if i + 1 < len(G) else p + 18
            if G[i - 1][0] == " " and i: l = max(l, p - 22)
            if i + 1 < len(G) and G[i + 1][0] == " ": r = min(r, p + 22)
            if r - l < 6: continue
            ctx = c
            if c in "cs" and i + 1 < len(G) and G[i + 1][0] == "h": ctx = c + "(h)"
            L0, R0 = int(max(0, l)), int(min(W, r))
            if R0 - L0 < 6: continue
            cr = im.crop((L0, y0, R0, y1))
            if neighbours:
                pv = G[i - 1][0] if i else " "; nx = G[i + 1][0] if i + 1 < len(G) else " "
                yield c, ctx, cr, pv, nx
            else: yield c, ctx, cr
def prep(cr):
    w, h = cr.size; s = 48 / h; cr = cr.resize((max(4, int(w * s)), 48)); sq = Image.new("L", (48, 48), int(np.median(np.asarray(cr))))
    sq.paste(cr.crop((max(0, (cr.size[0] - 48) // 2), 0, max(0, (cr.size[0] - 48) // 2) + 48, 48)), (max(0, (48 - cr.size[0]) // 2), 0))
    a = np.asarray(sq, float); a = (a - a.mean()) / (a.std() + 1e-6)
    return hog(a, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
if __name__ == "__main__":
    want = {"a", "o", "r", "s", "y", "k", "t", "p", "f", "d", "c(h)", "s(h)"}; pools = {k: [] for k in want}
    for c, ctx, cr in glyphs():
        for key in (c, ctx):
            if key in want and len(pools[key]) < 4000: pools[key].append(cr)
    print({k: len(v) for k, v in pools.items()})
    F = {k: np.array([prep(c) for c in v]) for k, v in pools.items() if v}
    rng = np.random.default_rng(0)
    def test(A, B, n=1500):
        n = min(n, len(A), len(B)); A = A[rng.choice(len(A), n, replace=False)]; B = B[rng.choice(len(B), n, replace=False)]
        X = np.vstack([A, B]); y = np.r_[np.zeros(n), np.ones(n)]; Z = PCA(30, random_state=0).fit_transform(X)
        g = GaussianMixture(2, n_init=5, random_state=0).fit(Z).predict(Z)
        acc = cross_val_score(LogisticRegression(max_iter=2000), Z, y, cv=5).mean()
        return dict(n=int(n), ari=float(adjusted_rand_score(y, g)), cv_acc=float(acc))
    res = {}
    for a, b in (("o", "d"), ("k", "y"), ("a", "o"), ("r", "s"), ("o", "y"), ("a", "y"), ("k", "t"), ("p", "f"), ("c(h)", "s(h)")):
        if a in F and b in F and len(F[a]) > 50 and len(F[b]) > 50: res[f"{a}/{b}"] = test(F[a], F[b])
    o = F["o"][rng.permutation(len(F["o"]))]; res["o/o random split (negative)"] = test(o[: len(o) // 2], o[len(o) // 2:])
    pos = np.mean([res[k]["ari"] for k in ("o/d", "k/y")])
    for k, v in res.items():
        v["verdict"] = "control" if k in ("o/d", "k/y") or "negative" in k else ("visibly distinct" if v["ari"] >= 0.5 * pos else "not separable without labels" if v["ari"] < 0.05 else "intermediate")
        print(f"{k:28s} n={v['n']:5d} ARI {v['ari']:.3f}  cv-acc {v['cv_acc']:.3f}  {v['verdict']}")
    res["_positive_mean_ari"] = float(pos); json.dump(res, open(D / "out_glyph_separability.json", "w"), indent=1)
