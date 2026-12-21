"""Pre-registered (NOTES 2026-11-23): every VMS homophonic cell at seeds 1-3, keep the best training objective, judge by the lead rule. -> data/out_homophonic_best3.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import homophonic_attack as H
def job(a):
    if not hasattr(H, "LM"): H.init()
    S, lang, seed = a; tr, te, M = H.vms_streams()[S]; lm = H.LM[lang]; mp = H.solve(tr, M, lm, seed, H.ITERS[S])
    Hh, cov, smp = H.evaluate(te, mp, lm, H.VOC[lang]); obj = float(H.score_all(mp[tr].astype(np.int32), lm[0])) / len(tr)
    return dict(stream=S, lang=lang, seed=seed, obj=obj, H=Hh, coverage=cov, sample=smp[:120])
if __name__ == "__main__":
    H.init(); jobs = [(S, L, s) for S in ("S1", "S2", "S3") for L in H.LM for s in (1, 2, 3)]
    with ProcessPoolExecutor(8, initializer=H.init) as ex: res = list(ex.map(job, jobs))
    old = json.load(open(R / "data/out_homophonic_attack.json"))["runs"]; out = {"runs": res, "cells": []}
    for S in ("S1", "S2", "S3"):
        nl = [x for x in old if x["stream"] == S and x["tag"] in ("shuffle", "markov")]; cen = []
        for l in {x["lang"] for x in nl}: nh = [x["H"] for x in nl if x["lang"] == l]; cen += [h - np.mean(nh) for h in nh]
        sd = float(np.std(cen))
        for L in H.LM:
            rs = [r for r in res if r["stream"] == S and r["lang"] == L]; b = max(rs, key=lambda r: r["obj"])
            nh = [x["H"] for x in nl if x["lang"] == L]; nc = [x["coverage"] for x in nl if x["lang"] == L]
            z = (np.mean(nh) - b["H"]) / sd; lead = b["H"] < min(nh) and z >= 4 and b["coverage"] > max(nc)
            out["cells"].append(dict(stream=S, lang=L, best_seed=b["seed"], objs=[r["obj"] for r in rs], H=b["H"], z=float(z), coverage=b["coverage"], lead=bool(lead)))
            print(S, f"{L:10s} objs {[round(r['obj'],3) for r in rs]} best seed {b['seed']} H {b['H']:.3f} z {z:+.1f} cov {b['coverage']:.3f}/{max(nc):.3f}", "LEAD" if lead else "", b["sample"][:40], flush=True)
    print("leads:", [(c["stream"], c["lang"]) for c in out["cells"] if c["lead"]]); json.dump(out, open(R / "data/out_homophonic_best3.json", "w"), indent=1)
