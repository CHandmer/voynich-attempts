"""Pre-registered 2026-12-16 (NOTES): physical gaps vs word spaces (G1) and vs word-bigram PMI within glyph-pair strata (G2). Train folios, own OCR."""
import re, json, math, random, pathlib, sys
from collections import Counter, defaultdict
import numpy as np
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R)]
from vms.streams import _sp
OFFSET = 23; UN = ("cth", "ckh", "cph", "cfh", "ch", "sh")
def on(w): return next((u for u in UN if w.startswith(u)), w[:1])
split0 = json.load(open(D / "ocr/split/folio_split.json"))
img_fol = {p["i"]: p["folios"][0] for p in json.load(open(R / "site/data/pages.json")) if p.get("folios")}
def otsu(a):
    h = np.bincount(a.ravel(), minlength=256).astype(float); p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256)); mt = mu[-1]
    sb = (mt * w - mu) ** 2 / (w * (1 - w) + 1e-12); return int(np.argmax(sb))
pairs = []   # (img, norm_gap, is_space, w1, w2)
words_all = []
for x in sorted((D / "glyphs/alto").glob("*.xml")):
    st = x.stem; img = int(st.split("_")[0]); f = img_fol.get(img)
    ws = []
    for m in re.finditer(r'<String [^>]*CONTENT="([^"]+)"[^>]*>(.*?)</String>', x.read_text(), re.S):
        gl = [int(g) for g in re.findall(r'<Glyph [^>]*HPOS="(\d+)"', m.group(2))]
        if len(gl) != len(m.group(1)): ws = None; break
        ws.append((m.group(1), gl))
    if not ws: continue
    words_all.append([w for w, _ in ws])
    if f is None or _sp(f, split0) != "train": continue
    pngp = D / f"ocr/frags/{st}.png"
    if not pngp.exists() or sum(len(w) for w, _ in ws) < 6: continue
    a = np.asarray(Image.open(pngp).convert("L")); H, W = a.shape
    band = a[int(0.35 * H):int(0.75 * H)]; ink = (band < otsu(a)).sum(0) > 0
    cs = [(c + OFFSET, wi, j) for wi, (w, gl) in enumerate(ws) for j, c in enumerate(gl)]
    sp = np.median(np.diff([c for c, _, _ in cs])) if len(cs) > 2 else None
    if not sp or sp <= 0: continue
    for (c0, w0, _), (c1, w1, _) in zip(cs, cs[1:]):
        lo, hi = max(0, int(c0)), min(W, int(c1))
        best = run = 0
        for v in ink[lo:hi]:
            run = 0 if v else run + 1; best = max(best, run)
        pairs.append((img, best / sp, w0 != w1, ws[w0][0], ws[w1][0]))
print(len(pairs), "glyph pairs", sum(p[2] for p in pairs), "word spaces", flush=True)
g = np.array([p[1] for p in pairs]); s = np.array([p[2] for p in pairs])
def auc(pos, neg):
    allv = np.concatenate([pos, neg]); rk = allv.argsort().argsort() + 1.0
    return float((rk[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
res = dict(n_pairs=len(pairs), n_space=int(s.sum()), G1_auc=auc(g[s], g[~s]),
           median_gap_space=float(np.median(g[s])), median_gap_within=float(np.median(g[~s])),
           frac_space_zero_gap=float((g[s] == 0).mean()), frac_within_gap_gt_median_space=float((g[~s] > np.median(g[s])).mean()))
from sklearn.mixture import GaussianMixture
lg = np.log1p(g).reshape(-1, 1); bic = {}
for k in (1, 2, 3):
    gm = GaussianMixture(k, random_state=0).fit(lg); bic[k] = float(gm.bic(lg))
    if k == 2: res["gmm2_means"] = sorted(float(np.expm1(m)) for m in gm.means_.ravel())
res["bic"] = bic; res["G1_read"] = "physically real" if res["G1_auc"] >= 0.9 else "mostly physical" if res["G1_auc"] >= 0.75 else "largely not physical"
hist, edges = np.histogram(g, bins=np.arange(0, 2.05, 0.1)); res["hist_all"] = hist.tolist(); res["hist_space"] = np.histogram(g[s], bins=edges)[0].tolist(); res["hist_edges"] = edges.round(2).tolist()
# G2
uni = Counter(); bi = Counter()
for L in words_all:
    uni.update(L); bi.update(zip(L, L[1:]))
N1 = sum(uni.values()); N2 = sum(bi.values())
def pmi(a, b): return math.log2((bi[(a, b)] / N2) / ((uni[a] / N1) * (uni[b] / N1)))
rows = [(p[1], pmi(p[3], p[4]), (p[3][-1], on(p[4]))) for p in pairs if p[2] and bi[(p[3], p[4])] >= 3]
x = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows])
def spear(a, b): ra = a.argsort().argsort(); rb = b.argsort().argsort(); return float(np.corrcoef(ra, rb)[0, 1])
obs = spear(x, y); strata = defaultdict(list)
for i, r in enumerate(rows): strata[r[2]].append(i)
rng = random.Random(0); le = 0; null = []
for _ in range(2000):
    yy = y.copy()
    for idx in strata.values():
        v = [y[i] for i in idx]; rng.shuffle(v); yy[idx] = v
    r_ = spear(x, yy); null.append(r_); le += r_ <= obs
res["G2"] = dict(n=len(rows), rho=obs, null_mean=float(np.mean(null)), rho_minus_null=obs - float(np.mean(null)), p_low=(le + 1) / 2001,
                 closer=bool(obs - np.mean(null) <= -0.05 and (le + 1) / 2001 < 0.01), raw_rho_unstratified=obs)
print(json.dumps(res, indent=0)); json.dump(res, open(R / "reports/gap_physical.json", "w"), indent=1)
