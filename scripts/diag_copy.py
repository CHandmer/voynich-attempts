"""Pre-registered (NOTES 2026-11-26): diagonal continuation of page-local alignment. Usage: python -I diag_copy.py controls | vms
-> data/out_diag_copy.json. Reuses vert_copy_audit text builders and J."""
import sys, json, random, pathlib, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import vert_copy_audit as V
OUT = R / "data/out_diag_copy.json"; NB, ND, THR = 200, 20, 0.5
def aligned(src, tgt):
    """(i, j) pairs: tgt word i and src word j interior, nearest midpoint within 6, and i+1, j+1 also interior."""
    ms, mt = V.mids(src), V.mids(tgt); Ls, Lt = len(src), len(tgt); out = []
    if Ls < 4 or Lt < 4: return out
    for i in range(1, Lt - 2):
        j = min(range(1, Ls - 1), key=lambda k: abs(ms[k] - mt[i]))
        if abs(ms[j] - mt[i]) <= 6 and j + 1 <= Ls - 2 and V.J(tgt[i], src[j]) >= THR: out.append((i, j))
    return out
def cont(src, tgt):
    a = aligned(src, tgt); return sum(V.J(tgt[i + 1], src[j + 1]) for i, j in a), len(a)
def terms(pages, grp, rng):
    idx = collections.defaultdict(list)
    for p, pg in enumerate(pages):
        for l in pg: idx[(grp[p], len(l))].append((p, len(" ".join(l)), l))
    T = []
    for p, pg in enumerate(pages):
        so = no = sn = nn = 0.0
        for t in range(1, len(pg)):
            for s in range(t):
                a, b = cont(pg[s], pg[t]); so += a; no += b
                L = len(" ".join(pg[s])); cand = [l for q, c, l in idx[(grp[p], len(pg[s]))] if q != p and abs(c - L) <= 3]
                if not cand: continue
                for _ in range(ND):
                    x, y = cont(rng.choice(cand), pg[t]); sn += x / ND; nn += y / ND
        T.append((so, no, sn, nn))
    return np.array(T)
def est(M):
    return M[:, 0].sum() / max(M[:, 1].sum(), 1e-9) - M[:, 2].sum() / max(M[:, 3].sum(), 1e-9)
def job(name):
    if name == "VMS":
        import byear_curB2 as B
        fs = [f for f in B.ZL if any(l.locus_type == "P" and l.words for l in f.loci)]
        pages = [[list(l.words) for l in f.loci if l.locus_type == "P" and l.words] for f in fs]; grp = [f.meta.get("L") for f in fs]
    else: pages = [pg for pg in V.text(name) if len(pg) >= 2]; grp = [0] * len(pages)
    T = terms(pages, grp, random.Random(3)); rng = np.random.default_rng(0)
    def ci(M):
        bs = [est(M[rng.integers(0, len(M), len(M))]) for _ in range(NB)]; return [float(est(M)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    r = dict(D=ci(T), n_obs=float(T[:, 1].sum()), n_null=float(T[:, 3].sum()))
    if name == "VMS":
        g = np.array(grp)
        for L in ("A", "B"): r[L] = ci(T[g == L])
    return name, r
if __name__ == "__main__":
    res = json.load(open(OUT)) if OUT.exists() else {}
    if sys.argv[1] == "controls":
        names = [f"timm:page:{s}" for s in list(range(201, 206)) + list(V.SEEDS)] + V.NATS
        with ProcessPoolExecutor(2) as ex:
            for n, r in ex.map(job, [n for n in names if n not in res]):
                res[n] = r; print(n, r, flush=True); json.dump(res, open(OUT, "w"), indent=1)
        g1 = sum(res[f"timm:page:{s}"]["D"][1] > 0 for s in range(201, 206)); g0 = sum(res[n]["D"][1] > 0 for n in V.NATS)
        med = float(np.median([res[f"timm:page:{s}"]["D"][0] for s in range(201, 206)]))
        res["gates"] = dict(GD1=g1 >= 4, n_power=g1, GD0=g0 <= 1, n_nat_pos=g0, timm_med=med); print("GATES", res["gates"], flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    else:
        g = res["gates"]; assert g["GD1"] and g["GD0"], "gates failed: VMS not read"
        _, v = job("VMS"); res["VMS"] = v; d, lo, hi = v["D"]
        res["verdict"] = "copy-like continuation" if lo > 0 else ("no continuation" if hi < g["timm_med"] else "inconclusive")
        print("VMS", v, "->", res["verdict"], flush=True); json.dump(res, open(OUT, "w"), indent=1)
