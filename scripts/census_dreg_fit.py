"""Batch 5 (NOTES 2026-12-03): fit Dreg's persistence s to W6 ALONE (grid 0.0..0.9 step 0.1, seeds 901-902, K=5 within-line nulls;
pick s whose mean W6 E is nearest the VMS's +0.076), then report the prefix-repeat ratio R-pre (adjacent same-prefix rate / same under
within-line shuffle; VMS 1.05) for Dreg and DregA at that s. Fitting seeds differ from the census seeds 301-305. -> data/out_census_dreg_fit.json"""
import sys, json, random, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, core_syllable as CS
V = C.vms_pages(); C.set_text_class("Dreg:0"); W6 = next(r for r in C.ROWS if r["id"] == "W6")
def w6(P, seed): return C.summarise(C.terms(W6, P, random.Random(seed), 5))["E"]
def rpre(P, seed):
    rng = random.Random(seed); pre = lambda w: CS.dec(w)[0]
    def rate(Q): return np.mean([pre(a) == pre(b) for p in Q for l in p["lines"] for a, b in zip(l, l[1:])])
    return rate(P) / np.mean([rate(C.n_line(P, rng)) for _ in range(5)])
out = dict(grid={})
for s in [round(0.1 * i, 1) for i in range(10)]:
    C.DREG_S = s; out["grid"][s] = float(np.mean([w6(C.dice("Dreg", sd, V), sd) for sd in (901, 902)])); print(s, round(out["grid"][s], 4), flush=True)
best = min(out["grid"], key=lambda k: abs(out["grid"][k] - 0.076)); out["s"] = best; C.DREG_S = best
out["Rpre"] = {k: [float(rpre(C.dice(k, sd, V), sd)) for sd in (901, 902)] for k in ("Dreg", "DregA")}
C.set_text_class("VMS"); out["Rpre_VMS"] = float(rpre(V, 1)); print(json.dumps(out)); json.dump(out, open(R / "data/out_census_dreg_fit.json", "w"), indent=1)
