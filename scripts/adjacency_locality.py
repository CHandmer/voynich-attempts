"""Pre-registered (NOTES.md): adjacency or local vocabulary? L_k (lags 1-3, within-page null), W (within-line order null), Asym.
Lines are first filtered to words > 2 glyphs; adjacency is defined on the filtered lines. Page-bootstrap SE (200; 5 null reps inside the
bootstrap, 50 for point estimates). -> data/out_adjacency_locality.json"""
import sys, json, pathlib
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_checks as MC, minimal_order_types as MT
OWN = MC.OWN; K = 51
def mi(a, b):
    c = np.bincount(a * K + b, minlength=K * K).astype(float); n = c.sum(); c = c.reshape(K, K); pa, pb = c.sum(1), c.sum(0); m = c > 0
    return float((c[m] / n * np.log2(c[m] * n / np.outer(pa, pb)[m])).sum())
def prep(P):
    top = {w: i for i, (w, _) in enumerate(Counter(w for v in P.values() for l in v for w in l if len(w) > 2).most_common(50))}
    return [[np.array([top.get(w, 50) for w in l if len(w) > 2]) for l in v] for v in P.values()]
def lagpairs(pages, k):
    A, B, G = [], [], []
    for pi, ls in enumerate(pages):
        for l in ls:
            if len(l) > k: A.append(l[:-k]); B.append(l[k:]); G.append(np.full(len(l) - k, pi))
    return (np.concatenate(A), np.concatenate(B), np.concatenate(G)) if A else (np.zeros(0, int),) * 3
def pageshuf(b, g, rng):
    o = np.lexsort((rng.random(len(b)), g)); s = np.argsort(g, kind="stable"); out = np.empty_like(b); out[s] = b[o]; return out
def stats(pages, reps, rng, nsub=None):
    r = {}; P = {k: lagpairs(pages, k) for k in (1, 2, 3)}; n = nsub or min(len(P[k][0]) for k in P)
    for k, (a, b, g) in P.items():
        idx = rng.choice(len(a), n, replace=False); a, b, g = a[idx], b[idx], g[idx]
        r[f"L{k}"] = mi(a, b) - np.mean([mi(a, pageshuf(b, g, rng)) for _ in range(reps)])
    a, b, _ = P[1]; real = mi(a, b); nul, asn = [], []
    def asym(a, b):
        m = (a < 50) & (b < 50) & (a != b); c = np.bincount(a[m] * K + b[m], minlength=K * K).reshape(K, K).astype(float); t = c + c.T; d = c - c.T
        u = np.triu(t > 0, 1); return float((d[u] ** 2 / t[u]).sum())
    for _ in range(reps):
        sh = [[rng.permutation(l) for l in ls] for ls in pages]; a2, b2, _ = lagpairs(sh, 1); nul.append(mi(a2, b2)); asn.append(asym(a2, b2))
    r["W"] = real - np.mean(nul); r["Asym"] = asym(a, b); r["Asym_null_mean"] = float(np.mean(asn)); r["Asym_null_sd"] = float(np.std(asn)); r["n"] = n
    return r
if __name__ == "__main__":
    T, _ = MT.page_types(OWN); out = {}
    for nm, sel in (("all", lambda t: True), ("A-like", lambda t: t == 0), ("B-like", lambda t: t == 1)):
        pages = prep({k: v for k, v in OWN.items() if sel(T[k])}); rng = np.random.default_rng(0)
        pt = stats(pages, 50, rng); boots = []
        for _ in range(200):
            bs = [pages[i] for i in rng.integers(0, len(pages), len(pages))]; boots.append(stats(bs, 5, rng, nsub=None))
        se = {k: float(np.std([b[k] for b in boots])) for k in ("L1", "L2", "L3", "W")}
        se["L1-L2"] = float(np.std([b["L1"] - b["L2"] for b in boots]))
        pt = {k: float(v) for k, v in pt.items()}; pt["L1-L2"] = pt["L1"] - pt["L2"]
        az = (pt["Asym"] - pt["Asym_null_mean"]) / pt["Asym_null_sd"]
        adj = pt["W"] > 3 * se["W"] and pt["L1-L2"] > 3 * se["L1-L2"]
        loc = pt["W"] < 2 * se["W"] or (abs(pt["L1-L2"]) < 2 * se["L1-L2"] and pt["L2"] > 3 * se["L2"])
        out[nm] = {"est": pt, "se": se, "Asym_z": az, "verdict": "adjacency-specific" if adj else "local vocabulary" if loc else "mixed"}
        print(nm, {k: f"{pt[k]:.4f}±{se.get(k, 0):.4f}" for k in ("L1", "L2", "L3", "L1-L2", "W")}, f"Asym z {az:+.1f}", out[nm]["verdict"], flush=True)
    json.dump(out, open(D / "out_adjacency_locality.json", "w"), indent=1)
