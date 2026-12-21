"""Diagnostic (2026-12-11, advisor): is the true key the optimum of the climb's own objective? Value of the TRUE key on the same 40 shuffled
fit blocks the climb maximised (CL_SHUF=0.75 arm), vs the climb's final fit value. -> reports/climb_truthfit.json"""
import os, sys, json, random, collections, pathlib
os.environ.setdefault("NE_NPERM", "2")
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE
R = MD.R; NB = 40; out = {}; S = NE.Scorer(); C = json.load(open(R / "reports/climb_shuf75.json"))
for spec in ("fresh:ita", "fresh:frm", "fresh:enm", "fresh:lat"):
    P, truth = MD.plant(spec, "one-to-one", 5); r7 = random.Random(7)
    P = {k: [r7.sample(l, len(l)) if r7.random() < 0.75 else list(l) for l in ls] for k, ls in P.items()}; fit, held = MD.split(P)
    fc = collections.Counter(w for l in fit for w in l); types = [w for w, c in fc.most_common() if c >= 10]; tk = {t: truth[t] for t in types}
    nbl = len(fit) // NE.BLOCK; idx = np.linspace(0, nbl - 1, NB).astype(int); BL = [fit[i * NE.BLOCK:(i + 1) * NE.BLOCK] for i in idx]
    cache = [NE.block_score(S, b, tk, "bracket", seed=j) for j, b in enumerate(BL)]
    v = sum(a for a, _ in cache) / max(1, sum(b for _, b in cache)) + NE.channel(fit, tk)
    out[spec] = dict(truth_fit_value=round(v, 4), climb_final_fit_value=C[spec]["history"][-1]["value"], rank_start_fit_value=C[spec]["history"][0]["value"])
    print(spec, out[spec], flush=True)
json.dump(out, open(R / "reports/climb_truthfit.json", "w"), indent=1)
