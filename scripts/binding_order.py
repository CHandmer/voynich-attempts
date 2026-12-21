"""Pre-registered (NOTES.md): is the current binding order locally informative? Text similarity of (verso of leaf N1, recto of leaf N2) by leaf
distance in the foliation, within the same own page type and image cluster; leaf bootstrap. -> data/out_binding_order.json"""
import sys, json, re, pathlib
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_types as MT
OCR = json.load(open(D / "ocr/site_ocr.json")); PAGES = json.load(open(R / "site/data/pages.json"))
side_text = defaultdict(Counter)
for f, rows in OCR.items():
    m = re.match(r"f(\d+)([rv])", f)
    if not m: continue
    for _, t, *_ in rows: side_text[(int(m[1]), m[2])].update(w for w in re.split(r"[.\s,]+", t) if len(w) > 2)
sides = {k: c for k, c in side_text.items() if sum(c.values()) >= 40}
# own page type and image cluster per side, via the canvas holding it
T, _ = MT.page_types(MT.OWN); clus = {}
for c, names in json.load(open(D / "img/page_clusters.json")).items():
    for n in names: clus[int(n[:3])] = c
ptype, pclus, canvas = {}, {}, {}
for p in PAGES:
    for f in p["folios"]:
        m = re.match(r"f(\d+)([rv])", f)
        if m: k = (int(m[1]), m[2]); canvas.setdefault(k, p["i"]); pclus.setdefault(k, clus.get(p["i"])); ptype.setdefault(k, T.get(f"{p['i']:03d}"))
E = np.load(D / "img/embed_pages.npz", allow_pickle=True); emb = {int(n[:3]): v / np.linalg.norm(v) for n, v in zip(E["names"], E["feats"])}
vocab = sorted({w for c in sides.values() for w in c}); vi = {w: i for i, w in enumerate(vocab)}
def vec(c):
    x = np.zeros(len(vocab))
    for w, v in c.items(): x[vi[w]] = np.sqrt(v)
    return x / np.linalg.norm(x)
V = {k: vec(c) for k, c in sides.items()}
leaves = sorted({n for n, _ in sides}); rank = {n: i for i, n in enumerate(sorted({n for n, _ in side_text}))}
BINS = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-15", 6, 15)]
pairs = []
for a in sides:
    for b in sides:
        if a[1] != ("r" if a == b else a[1]): pass
        n1, s1 = a; n2, s2 = b
        d = rank[n2] - rank[n1]
        ok = (d == 0 and s1 == "r" and s2 == "v") or (d >= 1 and s1 == "v" and s2 == "r")
        if not ok or d > 15: continue
        if ptype.get(a) is None or ptype.get(a) != ptype.get(b) or pclus.get(a) is None or pclus.get(a) != pclus.get(b): continue
        bn = next(nm for nm, lo, hi in BINS if lo <= d <= hi)
        ca, cb = canvas[a], canvas[b]
        pairs.append(dict(bin=bn, leaves=(n1, n2), text=float(V[a] @ V[b]), img=float(emb[ca] @ emb[cb]) if ca != cb else None))
def summary(P):
    return {nm: dict(n=sum(p["bin"] == nm for p in P), text=float(np.mean([p["text"] for p in P if p["bin"] == nm] or [np.nan])),
                     img=float(np.nanmean([p["img"] for p in P if p["bin"] == nm and p["img"] is not None] or [np.nan]))) for nm, _, _ in BINS}
S = summary(pairs); rng = np.random.default_rng(0); boots = []
L = sorted({n for p in pairs for n in p["leaves"]})
for _ in range(500):
    w = Counter(rng.choice(L, len(L)))
    def m(nm, key):
        num = den = 0.0
        for p in pairs:
            if p["bin"] != nm or p[key] is None: continue
            wt = w[p["leaves"][0]] * w[p["leaves"][1]]; num += wt * p[key]; den += wt
        return num / den if den else np.nan
    boots.append({f"{k}:{nm}": m(nm, k) for nm, _, _ in BINS for k in ("text", "img")})
def diff_se(k, a, b): return float(np.nanstd([x[f"{k}:{a}"] - x[f"{k}:{b}"] for x in boots]))
out = dict(bins=S, n_sides=len(sides))
for k in ("text", "img"):
    for a in ("0", "1", "2", "3-5"):
        out[f"{k} d{a} - d6-15"] = [S[a][k] - S["6-15"][k], diff_se(k, a, "6-15")]
t1 = out["text d1 - d6-15"]; t0 = out["text d0 - d6-15"]
out["verdict"] = ("locally informative" if t1[0] > 3 * t1[1] else
                  "locally uninformative" if abs(t1[0]) < 2 * t1[1] and t0[0] > 3 * t0[1] else
                  "no power" if not t0[0] > 3 * t0[1] else "intermediate")
print(json.dumps(S, indent=1)); [print(k, np.round(v, 4)) for k, v in out.items() if " - " in k]; print("verdict:", out["verdict"])
json.dump(out, open(D / "out_binding_order.json", "w"), indent=1)
