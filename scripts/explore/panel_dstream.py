"""2026-12-13, follow-up to the panel screen (registered rule: a passing fitness must be checked against keys optimised on Dstream).
ORDER on HELD Dstream blocks for the Dstream keys the earlier searches optimised, vs plant truths on held. -> reports/panel_dstream.json"""
import sys, json, pathlib, collections
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, filler_search as FS
C.MODE = "filler"; R = MD.R
if __name__ == "__main__":
    S = NE.Scorer(); fsr = json.load(open(R / "reports/filler_search.json")); RUNS = FS.runs(); spec, ls, P, rkey = RUNS[-1]; assert spec == "Dstream"
    fit, held = MD.split(P); FB, HB = FS.blocks(fit), FS.blocks(held); out = {}
    for nm, k in (("rank_pseudo", rkey), ("filler_search_opt", fsr["phase2"]["Dstream"]["best_key"])):
        k = {t: w for t, w in k.items()}
        for side, B in (("fit_all", FB), ("held", HB)):
            v, n = FS.order(S, B, k); i = np.random.default_rng(0).integers(0, len(v), (2000, len(v))); bs = v[i].sum(1) / n[i].sum(1)
            out[f"{nm} {side}"] = [round(float(v.sum() / n.sum()), 4), [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]]; print(nm, side, out[f"{nm} {side}"], flush=True)
    json.dump(out, open(R / "reports/panel_dstream.json", "w"), indent=1)
