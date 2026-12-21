"""Advisor follow-up 2026-12-12 (not a registered gate): score the saved optimised climb keys (climb_full*.json final_key, which were
optimised for full-key order gain) cut to the v3 top-100 types, on the v3 sparse-key order-gain fitness; paired block CI vs truth.
-> reports/fitness_v3_climbkeys.json"""
import sys, json, random, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK, fitness_curve2 as F2, fitness_curve3 as F3
R = MD.R
if __name__ == "__main__":
    S = NE.Scorer(); KEYS = {}
    for f in ("reports/climb_full.json", "reports/climb_full_lat.json"):
        for p, v in json.load(open(R / f)).items():
            if isinstance(v, dict) and "final_key" in v: KEYS[p] = v["final_key"]
    out = {}
    for spec, ls in SK.PLANTS:
        if spec not in KEYS: continue
        P, truth = MD.plant(spec, "one-to-one", 5); P = SK.shuffle(P, 0.75); fit, _ = MD.split(P)
        fc = collections.Counter(w for l in fit for w in l); types = [t for t, _ in fc.most_common()][:100]; BL = F2.blocks(fit)
        ck = {t: KEYS[spec][t] for t in types if t in KEYS[spec]}; tk = {t: truth[t] for t in types}; tk_same = {t: truth[t] for t in ck}
        res = {}
        for nm, k in (("truth100", tk), ("truth_on_climb_types", tk_same), ("climb", ck)):
            g, _, n = F3.score(S, BL, k, {}); res[nm] = (g, n)
        g1, n1 = res["truth_on_climb_types"]; g2, n2 = res["climb"]; idx = np.random.default_rng(0).integers(0, len(g1), (2000, len(g1)))
        bs = g1[idx].sum(1) / n1[idx].sum(1) - g2[idx].sum(1) / n2[idx].sum(1)
        acc = round(sum(fc[t] for t in ck if ck[t] == truth[t]) / sum(fc[t] for t in ck), 3)
        out[spec] = dict(n_types=len(ck), climb_tw_share=acc, **{nm: round(float(g.sum() / n.sum()), 4) for nm, (g, n) in res.items()},
                         truth_minus_climb=round(float(g1.sum() / n1.sum() - g2.sum() / n2.sum()), 4), ci=[round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)])
        print(spec, out[spec], flush=True); json.dump(out, open(R / "reports/fitness_v3_climbkeys.json", "w"), indent=1)
