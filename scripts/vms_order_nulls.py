"""Post-hoc nulls (advisor) on the VMS own OCR through vms/battery.py: (1) shuffle words within each page (line lengths kept),
(2) shuffle words within each line, (3) keep word order but re-wrap into random lines (as natural texts were treated).
10 seeds each. -> data/out_vms_order_nulls.json"""
import sys, json, pathlib, random
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.battery import battery, NAMES
import genre_wordorder as GW
OWN = GW.OWN
def page_shuffle(P, rng):
    out = {}
    for k, ls in P.items():
        w = [x for l in ls for x in l]; rng.shuffle(w); it = iter(w); out[k] = [[next(it) for _ in l] for l in ls]
    return out
def line_shuffle(P, rng): return {k: [rng.sample(l, len(l)) for l in ls] for k, ls in P.items()}
def rewrap(P, seed):
    """keep page membership and word order; re-cut each page's word stream into lines drawn from the own-OCR line-length distribution"""
    rng = random.Random(seed); out = {}
    for k, ls in P.items():
        w = [x for l in ls for x in l]; i, page = 0, []
        while i < len(w): n = rng.choice(GW.LL); page.append(w[i:i + n]); i += n
        out[k] = page
    return out
if __name__ == "__main__":
    J = json.load(open(D / "out_genre_wordorder.json")); ref, tol = J["ref"], J["tol"]
    res = {"ref": ref, "tol": tol}
    for name, fn in (("page-shuffle", lambda s: page_shuffle(OWN, random.Random(s))), ("line-shuffle", lambda s: line_shuffle(OWN, random.Random(s))), ("rewrap", lambda s: rewrap(OWN, s))):
        rs = [battery(fn(s), seed=s) for s in range(10)]
        res[name] = {n: [float(np.mean([r[n] for r in rs])), float(np.std([r[n] for r in rs]))] for n in NAMES}
    print(f"{'':14s}" + " ".join(f"{n.split('_')[0]:>8s}" for n in NAMES))
    print(f"{'VMS own':14s}" + " ".join(f"{ref[n]:8.3f}" for n in NAMES)); print(f"{'tol':14s}" + " ".join(f"{tol[n]:8.3f}" for n in NAMES))
    for k in ("page-shuffle", "line-shuffle", "rewrap"):
        print(f"{k:14s}" + " ".join(f"{res[k][n][0]:7.3f}{'' if abs(res[k][n][0] - ref[n]) <= tol[n] else '*'}" for n in NAMES))
    json.dump(res, open(D / "out_vms_order_nulls.json", "w"), indent=1)
