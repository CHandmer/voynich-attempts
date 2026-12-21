"""Post-hoc control (advisor): is the 48 px encoder's pair separation driven by glyph context (neighbouring ink / word position)?
(1) context-split negative controls: one glyph split by context (o after q vs o elsewhere; o word-initial vs word-medial; y word-final
vs y elsewhere; d before y vs d elsewhere). (2) context-matched disputed pairs: a vs o and y vs o restricted to the same (prev, next)
context, pooled over contexts with equal n per context. Uses data/glyphs/emb.npy and clusters_k30.npy. -> data/out_glyph_context.json"""
import sys, json, pathlib, numpy as np, torch
from collections import defaultdict
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import glyph_separability as G, glyph_dump as GD, os
SZ = int(os.environ.get("GLYPH_SZ", 48)); SUF = "" if SZ == 48 else f"_{SZ}"
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
def sep(cl, ia, ib, rng, n=1500):
    """pre-registered metric (clusters holding >= 80% of the pair), same as glyph_eval.sep but on index sets"""
    m = min(n, len(ia), len(ib))
    if m < 50: return None
    ia = rng.choice(ia, m, replace=False); ib = rng.choice(ib, m, replace=False); c = np.r_[cl[ia], cl[ib]]; y = np.r_[np.zeros(m), np.ones(m)]
    ks, cnt = np.unique(c, return_counts=True); o = np.argsort(-cnt); cum = np.cumsum(cnt[o]) / len(c)
    keep = np.isin(c, ks[o[:int(np.searchsorted(cum, 0.8)) + 1]]); c, y = c[keep], y[keep]
    ok = sum(max(y[c == k].sum(), (c == k).sum() - y[c == k].sum()) for k in np.unique(c)); base = max(y.mean(), 1 - y.mean())
    return float((ok / len(y) - base) / (1 - base))
def null(cl, ia, ib, reps=100):
    pool = np.r_[ia, ib]; rng = np.random.default_rng(7); v = []
    for r in range(reps):
        p = rng.permutation(pool); v.append(sep(cl, p[:len(ia)], p[len(ia):], np.random.default_rng(r)))
    return float(np.mean(v)), float(np.std(v))
if __name__ == "__main__":
    PV, NX, X = [], [], []
    for c, ctx, cr, pv, nx in G.glyphs(min_gc=0.0, neighbours=True):
        X.append(c); PV.append(pv); NX.append(nx)
    z = np.load(D / f"glyphs/crops{SUF}.npz"); keep = ((torch.tensor(z["x"], dtype=torch.float32)[:, None] / 255).flatten(1).sum(1) > 20 * (SZ / 48) ** 2).numpy()   # exactly as glyph_simclr.py
    assert len(PV) == len(keep) and (np.array(X) == z["label"]).all(), "order mismatch"
    PV = np.array(PV)[keep]; NX = np.array(NX)[keep]; lab = z["label"][keep]; ctx = z["ctx"][keep]
    cl = np.load(D / f"glyphs/clusters{SUF}_k30.npy"); assert len(cl) == len(lab)
    W = lambda m: np.where(m)[0]; res = {}
    rng = np.random.default_rng(0)
    neg = {"o after q vs o elsewhere": (W((lab == "o") & (PV == "q")), W((lab == "o") & (PV != "q"))),
           "o word-initial vs word-medial": (W((lab == "o") & (PV == " ")), W((lab == "o") & (PV != " ") & (NX != " "))),
           "y word-final vs y elsewhere": (W((lab == "y") & (NX == " ")), W((lab == "y") & (NX != " "))),
           "d before y vs d elsewhere": (W((lab == "d") & (NX == "y")), W((lab == "d") & (NX != "y"))),
           "e before e vs e before other": (W((lab == "e") & (NX == "e")), W((lab == "e") & (NX != "e")))}
    for k, (a, b) in neg.items():
        s = sep(cl, a, b, rng); mu, sd = null(cl, a, b); res[k] = dict(n=(len(a), len(b)), sep=s, null=mu, z=(s - mu) / sd)
        print(f"NEG  {k:32s} n={len(a)},{len(b)}  sep {s:.3f}  null {mu:.3f}±{sd:.3f}", flush=True)
    def matched(A, B, cap=200):
        g = defaultdict(lambda: ([], []))
        for i in W(lab == A): g[(PV[i], NX[i])][0].append(i)
        for i in W(lab == B): g[(PV[i], NX[i])][1].append(i)
        ia, ib = [], []
        for key, (x, y) in g.items():
            m = min(len(x), len(y), cap)
            if m >= 10: ia += list(rng.choice(x, m, replace=False)); ib += list(rng.choice(y, m, replace=False))
        return np.array(ia), np.array(ib), [k for k, (x, y) in g.items() if min(len(x), len(y)) >= 10]
    for A, B in (("a", "o"), ("o", "y"), ("a", "y"), ("r", "s"), ("o", "d"), ("k", "t")):
        ia, ib, keys = matched(A, B); s = sep(cl, ia, ib, rng, n=10 ** 9) if len(ia) else None
        if s is None: print(f"MATCH {A}/{B}: too few shared contexts"); continue
        mu, sd = null(cl, ia, ib); res[f"{A}/{B} context-matched"] = dict(n=len(ia), contexts=len(keys), sep=s, null=mu, z=(s - mu) / sd)
        print(f"MATCH {A}/{B:4s} n={len(ia)} in {len(keys)} contexts  sep {s:.3f}  null {mu:.3f}±{sd:.3f}  z {(s-mu)/sd:.1f}", flush=True)
    json.dump(res, open(D / f"out_glyph_context{SUF}.json", "w"), indent=1, default=str)
