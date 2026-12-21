"""Post-registration robustness check 2 of by-ear vs Currier B v3 (NOTES 2026-11-25). Fixes check 1: z denominator sqrt(sigma_B^2 + sigma_v^2)
(reference noise at P0, candidate noise at its own v), sigma measured at every grid v, grid + noise halves saved; nearest 10 rows scored held out with twins;
between-language false-match rate at each v. -> data/out_byear_curB3_grid2.json. python -I."""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import byear_curB2 as B2, port_languages as PL
K = PL.KEYS; NB = B2.NB; REF = B2.REF; ZC = 2.5; VS_ = sorted(set(P[0] for P in B2.GRID))
V3 = json.load(open(PL.D / "out_byear_curB3.json")); SB = V3["sigma"]
def job(name):
    ws = B2.words_of(name)
    return name, dict(grid=[(list(P), B2.be(ws, P, 0, 0)) for P in B2.GRID],
                      noise={str(v): (B2.be(ws, (v, 3, .05, .3), 0, 0), B2.be(ws, (v, 3, .05, .3), 0, PL.N)) for v in VS_})
def held(a):
    name, P = a; ws = B2.words_of(name); H = [B2.be(ws, tuple(P), s, PL.N) for s in (1, 2, 3)]; return name, {k: float(np.mean([h[k] for h in H])) for k in K}
SV = None
def zv(st, v): return {k: (st[k] - REF[k]) / np.sqrt(SB[k] ** 2 + SV[str(v)][k] ** 2) for k in K}
def mz(st, v): return max(abs(x) for x in zv(st, v).values())
if __name__ == "__main__":
    rows = sorted(k for k in V3["rows"] if not k.startswith("shuf:"))
    with ProcessPoolExecutor(2) as ex: R = dict(ex.map(job, rows))
    SV = {str(v): {k: float(1.4826 * np.median(np.abs([(R[r]["noise"][str(v)][0][k] - R[r]["noise"][str(v)][1][k]) / np.sqrt(2) for r in rows]))) for k in K} for v in VS_}
    fmr = {}
    for v in map(str, VS_):
        s = SV[v]; N = {r: R[r]["noise"][v] for r in rows}
        own = np.mean([all(abs(a[k] - b[k]) / (np.sqrt(2) * s[k]) <= ZC for k in K) for a, b in N.values()])
        fm = np.mean([all(abs(N[i][0][k] - N[j][1][k]) / (np.sqrt(2) * s[k]) <= ZC for k in K) for i in rows for j in rows if i != j])
        fmr[v] = dict(own=float(own), false=float(fm))
    res = {}
    for r in rows:
        sc = [(mz(st, P[0]), P, st) for P, st in R[r]["grid"]]; m, P, st = min(sc, key=lambda x: x[0])
        res[r] = dict(minmax=m, arg=P, z=zv(st, P[0]), raw=st, n_le=sum(x[0] <= ZC for x in sc))
    top = sorted(rows, key=lambda r: res[r]["minmax"])[:10]; cand = [r for r in rows if res[r]["minmax"] <= ZC]
    sel = sorted(set(top + cand))
    with ProcessPoolExecutor(2) as ex: HO = dict(ex.map(held, [(r, res[r]["arg"]) for r in sel] + [("shuf:" + r, res[r]["arg"]) for r in sel]))
    hz = {k: dict(z={a: round(b, 2) for a, b in zv(v, res[k.replace("shuf:", "")]["arg"][0]).items()}, mx=round(mz(v, res[k.replace("shuf:", "")]["arg"][0]), 2)) for k, v in HO.items()}
    print("SV", {v: {k: round(x, 4) for k, x in s.items()} for v, s in SV.items()}, flush=True)
    print("OWN/FALSE by v", fmr, flush=True)
    mm = [res[r]["minmax"] for r in rows]; print("train minmax: n<=2.5", sum(x <= ZC for x in mm), "n<=3", sum(x <= 3 for x in mm), "n<=3.5", sum(x <= 3.5 for x in mm), "median", round(float(np.median(mm)), 2), flush=True)
    for r in top: print("TOP", r, res[r]["arg"], round(res[r]["minmax"], 2), {k: round(x, 1) for k, x in res[r]["z"].items()}, "| held", hz[r]["mx"], "twin", hz["shuf:" + r]["mx"], flush=True)
    for r in cand: print("CAND", r, hz[r], "twin", hz["shuf:" + r], flush=True)
    print("REF", {k: round(v, 4) for k, v in REF.items()}, flush=True)
    json.dump(dict(SV=SV, fmr=fmr, res=res, top=top, cand=cand, held=HO, held_z=hz, grid={r: R[r]["grid"] for r in rows}, noise={r: R[r]["noise"] for r in rows}),
              open(PL.D / "out_byear_curB3_grid2.json", "w"), indent=1, default=float)
