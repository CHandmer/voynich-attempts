"""Follow-up (NOTES 2026-11-23): planted Portuguese/Polish S2 stuck at seed 1 but recovered at seed 2, so the Voynich S2/S3 runs for these
two languages are repeated at seeds 2 and 3 and judged by the lead rule against the existing nulls. -> data/out_homophonic_extra_seeds.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import homophonic_attack as H
def job(a):
    if not hasattr(H, "LM"): H.init()
    S, lang, seed = a; tr, te, M = H.vms_streams()[S]; return H.job(("vms", S, lang, tr, te, M, seed, None))
if __name__ == "__main__":
    jobs = [(S, L, s) for S in ("S2", "S3") for L in ("Portuguese", "Polish") for s in (2, 3)]
    with ProcessPoolExecutor(8, initializer=H.init) as ex: res = list(ex.map(job, jobs))
    old = json.load(open(R / "data/out_homophonic_attack.json"))["runs"]; out = []
    for r in res:
        S, L = r["stream"], r["lang"]; nl = [x for x in old if x["stream"] == S and x["tag"] in ("shuffle", "markov")]; cen = []
        for l in {x["lang"] for x in nl}: nh = [x["H"] for x in nl if x["lang"] == l]; cen += [h - np.mean(nh) for h in nh]
        sd = float(np.std(cen)); nh = [x["H"] for x in nl if x["lang"] == L]; nc = [x["coverage"] for x in nl if x["lang"] == L]
        z = (np.mean(nh) - r["H"]) / sd; lead = r["H"] < min(nh) and z >= 4 and r["coverage"] > max(nc); r.update(z=float(z), lead=bool(lead)); out.append(r)
        print(S, L, "seed", r["seed"], f"H {r['H']:.3f} cov {r['coverage']:.3f} | nulls {min(nh):.3f} cov max {max(nc):.3f} | z {z:+.1f}", "LEAD" if lead else "", r["sample"][:50], flush=True)
    json.dump(out, open(R / "data/out_homophonic_extra_seeds.json", "w"), indent=1)
