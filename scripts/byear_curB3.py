"""Pre-registered (NOTES 2026-11-25): by-ear vs Currier B v3, calibrated z criterion (level-matched half-split noise), power gate = own-half recovery.
-> data/out_byear_curB3.json. python -I."""
import sys, json, random, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import byear_curB2 as B2, port_languages as PL
K = PL.KEYS; NB = B2.NB; REF = B2.REF; P0 = (.35, 3, .05, .3); ZC = 2.5
REFW = B2.S(B2.flat(B2.ZL), NB)
def job_noise(name): ws = B2.words_of(name); return name, (B2.be(ws, P0, 0, 0), B2.be(ws, P0, 0, PL.N))
SIG = None
def z(st, ref): return {k: (st[k] - ref[k]) / (np.sqrt(2) * SIG[k]) for k in K}
def ok(st, ref, drop=()): zz = z(st, ref); return [k for k in K if k not in drop and abs(zz[k]) <= ZC]
def fitz(st): zz = z(st, REF); return sum(min(abs(zz[k]), 5) for k in K)
def job(a):
    name, sig = a; global SIG; SIG = sig; ws = B2.words_of(name); tr = [(P, B2.be(ws, P, 0, 0)) for P in B2.GRID]; P, st = min(tr, key=lambda x: fitz(x[1]))
    H = [B2.be(ws, P, s, PL.N) for s in (1, 2, 3)]; held = {k: float(np.mean([h[k] for h in H])) for k in K}
    return name, dict(best=P, held=held, ok=ok(held, REF), z=z(held, REF), ok_whole=ok(held, REFW))
if __name__ == "__main__":
    O = json.load(open(PL.OUT)); rows = sorted(k for k, v in O["byear"].items() if v)
    with ProcessPoolExecutor(2) as ex: NZ = dict(ex.map(job_noise, rows))
    SIG = {k: float(1.4826 * np.median(np.abs([(a[k] - b[k]) / np.sqrt(2) for a, b in NZ.values()]))) for k in K}
    rec = [all(abs(a[k] - b[k]) / (np.sqrt(2) * SIG[k]) <= ZC for k in K) for a, b in NZ.values()]; power = float(np.mean(rec)); gate = power >= 0.8
    rk = list(NZ); fm = [all(abs(NZ[i][0][k] - NZ[j][1][k]) / (np.sqrt(2) * SIG[k]) <= ZC for k in K) for i in rk for j in rk if i != j]
    print("SIGMA", {k: round(v, 4) for k, v in SIG.items()}, "\nPOWER", round(power, 3), "gate", gate, "| false-match between languages", round(float(np.mean(fm)), 4), flush=True)
    out = dict(NB=NB, REF=REF, REF_whole=REFW, sigma=SIG, power=power, gate=gate, false_match=float(np.mean(fm)))
    if gate:
        R = {}
        with ProcessPoolExecutor(2) as ex:
            for k, v in ex.map(job, [(r, SIG) for r in rows]): R[k] = v; print(k, v["best"], len(v["ok"]), sorted(set(K) - set(v["ok"])), flush=True)
            m = [k for k in rows if len(R[k]["ok"]) == 8]; m7 = [k for k in rows if len(ok(R[k]["held"], REF, ("S2_zipf",))) == 7]
            for k, v in ex.map(job, [("shuf:" + r, SIG) for r in sorted(set(m + m7))]): R[k] = v
        ctl = {"VMS Currier A": B2.S(B2.flat(B2.AF))}
        import p3_ruler as P3; P3.setup()
        for nm, kw in (("Gemini defaults", {}), ("Gemini best", dict(copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0))):
            sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42, **kw); ctl[nm] = B2.S([w for _, _, ls in sp for l in ls for w in l], NB)
        ctl = {k: dict(st=v, ok=ok(v, REF), z=z(v, REF)) for k, v in ctl.items()}
        for k, v in ctl.items(): print("control", k, len(v["ok"]), {x: round(y, 1) for x, y in v["z"].items()}, flush=True)
        match = [k for k in m if len(R["shuf:" + k]["ok"]) < 8]; match7 = [k for k in m7 if len(ok(R["shuf:" + k]["held"], REF, ("S2_zipf",))) < 7]
        import collections
        outside = collections.Counter(x for k in rows for x in K if x not in R[k]["ok"])
        summ = dict(match=match, match_noS2=match7, n_S2_ok=sum("S2_zipf" in R[k]["ok"] for k in rows), outside=dict(outside), match_whole=[k for k in rows if len(R[k]["ok_whole"]) == 8], n=len(rows))
        print("SUMMARY", summ, flush=True); out.update(rows=R, controls=ctl, summary=summ)
    else: print("POWER GATE FAILED", flush=True)
    json.dump(out, open(PL.D / "out_byear_curB3.json", "w"), indent=1, default=float)
