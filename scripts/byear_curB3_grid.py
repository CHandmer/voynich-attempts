"""Post-registration robustness check of by-ear vs Currier B v3 (NOTES 2026-11-25): (1) every grid point's train z, min over grid of max_k|z_k| per row,
independent of the fit objective; (2) half-split sigma at v 0/.1/.2 (same recipe as v3 SIGMA) to re-express low-v gaps; (3) Currier A vs B size-matched.
Any row with a grid point at max|z| <= 2.5 is scored held out with its twin. -> data/out_byear_curB3_grid.json. python -I."""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import byear_curB2 as B2, port_languages as PL
K = PL.KEYS; NB = B2.NB; REF = B2.REF; ZC = 2.5; VS_ = (0, .1, .2)
V3 = json.load(open(PL.D / "out_byear_curB3.json")); SIG0 = V3["sigma"]
def job(name):
    ws = B2.words_of(name)
    grid = [(list(P), B2.be(ws, P, 0, 0)) for P in B2.GRID]
    nz = {str(v): (B2.be(ws, (v, 3, .05, .3), 0, 0), B2.be(ws, (v, 3, .05, .3), 0, PL.N)) for v in VS_}
    return name, dict(grid=grid, noise=nz)
def held(a):
    name, P = a; ws = B2.words_of(name); H = [B2.be(ws, tuple(P), s, PL.N) for s in (1, 2, 3)]; return name, {k: float(np.mean([h[k] for h in H])) for k in K}
def mz(st, sig): return max(abs(st[k] - REF[k]) / (np.sqrt(2) * sig[k]) for k in K)
if __name__ == "__main__":
    rows = sorted(k for k in V3["rows"] if not k.startswith("shuf:"))
    with ProcessPoolExecutor(2) as ex: R = dict(ex.map(job, rows))
    SIGV = {v: {k: float(1.4826 * np.median(np.abs([(R[r]["noise"][v][0][k] - R[r]["noise"][v][1][k]) / np.sqrt(2) for r in rows]))) for k in K} for v in map(str, VS_)}
    sigfor = lambda P: SIGV[str(P[0])] if P[0] in VS_ else SIG0
    res = {}
    for r in rows:
        g = R[r]["grid"]; a = [mz(st, SIG0) for _, st in g]; b = [mz(st, sigfor(P)) for P, st in g]
        res[r] = dict(minmax_P0=min(a), arg_P0=g[int(np.argmin(a))][0], minmax_lv=min(b), arg_lv=g[int(np.argmin(b))][0],
                      minmax_noS2_lv=min(max(abs(st[k] - REF[k]) / (np.sqrt(2) * sigfor(P)[k]) for k in K if k != "S2_zipf") for P, st in g))
    low = {r: {k: round((V3["rows"][r]["held"][k] - REF[k]) / (np.sqrt(2) * sigfor(V3["rows"][r]["best"])[k]), 1) for k in K} for r in rows if "S2_zipf" in V3["rows"][r]["ok"]}
    cand = [r for r in rows if min(res[r]["minmax_P0"], res[r]["minmax_lv"]) <= ZC]; HO = {}
    if cand:
        with ProcessPoolExecutor(2) as ex:
            jobs = [(r, res[r]["arg_P0"] if res[r]["minmax_P0"] <= res[r]["minmax_lv"] else res[r]["arg_lv"]) for r in cand]
            jobs += [("shuf:" + r, P) for r, P in jobs]
            HO = dict(ex.map(held, jobs))
    A = B2.flat(B2.AF); nA = min(len(A), NB); SA, SB = B2.S(A, nA), B2.S(B2.BS, nA)
    za = {k: round((SA[k] - SB[k]) / (np.sqrt(2) * SIG0[k]), 1) for k in K}
    print("SIGV", {v: {k: round(x, 4) for k, x in s.items()} for v, s in SIGV.items()}, "\nSIG0", SIG0, flush=True)
    print("ratio SIGV/SIG0", {v: {k: round(s[k] / SIG0[k], 2) for k in K} for v, s in SIGV.items()}, flush=True)
    mm = sorted((min(x["minmax_P0"], x["minmax_lv"]), r) for r, x in res.items()); print("MINMAX best 10", [(r, round(v, 2)) for v, r in mm[:10]], flush=True)
    print("MINMAX noS2 (lv) <=2.5:", sum(x["minmax_noS2_lv"] <= ZC for x in res.values()), flush=True)
    print("LOWV re-expressed", low, flush=True); print("CAND", cand, "HELD", {k: {a: round(abs(v[a] - REF[a]) / (np.sqrt(2) * SIG0[a]), 1) for a in K} for k, v in HO.items()}, flush=True)
    print("CurrierA vs B size-matched", nA, za, flush=True)
    json.dump(dict(SIGV=SIGV, res=res, lowv=low, cand=cand, held=HO, A_vs_B=dict(n=nA, z=za, A=SA, B=SB)), open(PL.D / "out_byear_curB3_grid.json", "w"), indent=1, default=float)
