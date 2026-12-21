"""Pre-registered (NOTES 2026-11-22): do form-unrelated words co-vary across pages beyond spelling families? Families-only null with
fitted beta; negative and planted-topic positive controls through the same pipeline. -> data/out_family_null_topics.json"""
import sys, json, pathlib, random
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import colocality as CO, robust_checks as RC, multilang_stats as M, genre_wordorder as GW
BETAS = (0, .25, .5, 1, 2, 4); NNULL = 40
class Corpus:
    def __init__(self, pages):
        self.pages = [p for p in pages if len(p) >= 60]; self.sizes = np.array([len(p) for p in self.pages])
        cnt = Counter(w for p in self.pages for w in p); self.V = [w for w, _ in cnt.most_common()]; self.vi = {w: i for i, w in enumerate(self.V)}
        self.f = np.array([cnt[w] for w in self.V], float)
        C = np.zeros((len(self.pages), len(self.V)))
        for j, p in enumerate(self.pages):
            for w in p: C[j, self.vi[w]] += 1
        self.C = C
        dist = cdist(self.V, self.V, scorer=Levenshtein.distance, workers=8, score_cutoff=1); self.N = (dist == 1).astype(float)   # neighbour matrix
    def counts(self, pages):
        C = np.zeros((len(pages), len(self.V)))
        for j, p in enumerate(pages):
            for w in p: C[j, self.vi[w]] += 1
        return C
def bdist(corp, idx):
    T = [corp.V[i] for i in idx]; return cdist(T, T, scorer=Levenshtein.distance, workers=8)
def band_idx(f, band): return np.where((f >= 15) if band == "F" else ((f >= 5) & (f <= 14)))[0]
def assoc_means(C, sizes, idx, Dsub):
    X = C[:, idx].T / sizes[None, :]; X = X - X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12; A = X @ X.T
    iu = np.triu_indices(len(idx), 1); a = A[iu]; d = Dsub[iu]; return float(a[d == 1].mean()) if (d == 1).any() else float("nan"), float(a[d >= 3].mean())
def null_q(Cdata, corp, beta):
    n = Cdata.sum(1, keepdims=True); share = (Cdata @ corp.N) / n; gshare = (Cdata.sum(0) @ corp.N) / Cdata.sum()
    s = np.where(gshare[None, :] > 0, share / np.maximum(gshare[None, :], 1e-12), 1.0); f = Cdata.sum(0)
    q = f[None, :] * np.maximum(0.05, 1 + beta * (s - 1)); return q / q.sum(1, keepdims=True)
def draw(q, sizes, rng): return np.stack([rng.multinomial(n, q[j]) for j, n in enumerate(sizes)]).astype(float)
def pipeline(Cdata, corp, band, rng):
    f = Cdata.sum(0); idx = band_idx(f, band); Dsub = bdist(corp, idx); sizes = corp.sizes
    r1, r3 = assoc_means(Cdata, sizes, idx, Dsub)
    best = None
    for b in BETAS:
        q = null_q(Cdata, corp, b); vals = [assoc_means(draw(q, sizes, rng), sizes, idx, Dsub) for _ in range(8)]
        e1 = np.mean([v[0] for v in vals]); gap = abs(e1 - r1)
        if best is None or gap < best[0]: best = (gap, b, q)
    _, b, q = best; nl = [assoc_means(draw(q, sizes, rng), sizes, idx, Dsub)[1] for _ in range(NNULL)]
    return dict(beta=b, types=len(idx), real_d1=r1, real_d3=r3, null_d3=float(np.mean(nl)), D=float((r3 - np.mean(nl)) / (np.std(nl) + 1e-12)))
def plant(Cbase_q, corp, band, gamma, rng):
    f = corp.f; idx = list(band_idx(f, band)); Db = bdist(corp, idx); pos = {i: k for k, i in enumerate(idx)}; rng.shuffle(idx); topics, used = [], set()
    for _ in range(10):
        t = []
        for i in idx:
            if i in used: continue
            if all(Db[pos[i], pos[j]] >= 3 for j in t): t.append(i); used.add(i)
            if len(t) == 15: break
        topics.append(t)
    q = Cbase_q.copy()
    for t in topics:
        pg = rng.choice(len(corp.sizes), max(1, len(corp.sizes) // 5), replace=False)
        for j in pg: q[j, t] *= gamma
    q /= q.sum(1, keepdims=True); return draw(q, corp.sizes, rng)
def run(corp, name, controls):
    out = {}; rng = np.random.default_rng(0)
    for band in ("F", "R"):
        r = pipeline(corp.C, corp, band, rng); res = dict(data=r)
        if controls:
            q0 = null_q(corp.C, corp, r["beta"])
            neg = [pipeline(draw(q0, corp.sizes, rng), corp, band, rng)["D"] for _ in range(10)]
            pos = {g: [pipeline(plant(q0, corp, band, g, rng), corp, band, rng)["D"] for _ in range(10)] for g in (1.5, 2, 3)}
            res.update(neg=neg, pos=pos, fp=sum(abs(x) > 3 for x in neg), power={g: sum(x > 3 for x in v) / 10 for g, v in pos.items()})
            res["valid"] = res["fp"] <= 1 and res["power"][2] >= 0.8
        out[band] = res
        msg = f"{name:24s} band {band}: types {r['types']:4d} beta {r['beta']:<4} d1 {r['real_d1']:.4f} d>=3 real {r['real_d3']:+.4f} null {r['null_d3']:+.4f} D {r['D']:+.2f}"
        if controls: msg += f" | neg |D|>3 {res['fp']}/10 power {res['power']} valid {res['valid']}"
        print(msg, flush=True)
    return out
if __name__ == "__main__":
    DL = RC.dialects(); OUT = {}
    for d in ("A", "B"):
        pages = [[w for l in DL[d][k] for w in l] for k in sorted(DL[d])]; OUT[f"VMS {d}"] = run(Corpus(CO.enc_pages(pages)), f"VMS own {d}-like", True)
    C = M.corpora(35000)
    for k in ("Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "English (KJV)"):
        w = [x for x in C[k] if x][:35000]; pages, i = [], 0
        for n in [sum(len(l) for l in v) for v in GW.OWN.values()]:
            if i >= len(w): break
            pages.append(w[i:i + n]); i += n
        OUT[k[:30]] = run(Corpus(pages), k[:24], False)
    v = {d: OUT[f"VMS {d}"] for d in ("A", "B")}
    for band in ("F", "R"):
        ok = all(v[d][band].get("valid") for d in v); Ds = [v[d][band]["data"]["D"] for d in v]
        verdict = "not powered/void" if not ok else "beyond families (topic-like)" if all(x > 3 for x in Ds) else "anti beyond families" if all(x < -3 for x in Ds) else "not detected beyond families"
        print(f"VERDICT band {band}: {verdict} (D A {Ds[0]:+.2f}, B {Ds[1]:+.2f})"); OUT[f"verdict_{band}"] = verdict
    json.dump(OUT, open(D / "out_family_null_topics.json", "w"), indent=1, default=float)
