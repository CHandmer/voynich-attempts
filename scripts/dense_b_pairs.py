"""Pre-registered (NOTES.md): fixed formula pairs in dense B sections? -> data/out_dense_b_pairs.json"""
import sys, json, re, pathlib
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_checks as MC, minimal_order_types as MT
OWN = MC.OWN; T, _ = MT.page_types(OWN); P = json.load(open(R / "site/data/pages.json"))
leaf = {f"{p['i']:03d}": int(re.match(r"(\d+)", p["label"])[1]) for p in P if re.match(r"(\d+)", p["label"])}
B = {k: v for k, v in OWN.items() if T[k] == 1 and k in leaf}
def pc(PP): return Counter((a, b) for v in PP.values() for l in v for a, b in zip(l, l[1:]) if len(a) > 2 and len(b) > 2)
out = {}
for nm, lo, hi in (("S1 leaves 75-84", 75, 84), ("S2 leaves 103-116", 103, 116)):
    sec = {k: v for k, v in B.items() if lo <= leaf[k] <= hi}; ls = sorted({leaf[k] for k in sec})
    halves = [{k: v for k, v in sec.items() if ls.index(leaf[k]) % 2 == h} for h in (0, 1)]; r = {"pages": len(sec)}
    for d in (0, 1):
        A, H = halves[d], halves[1 - d]; TR = {k: v for k, v in B.items() if k not in H}
        kE, kS = MC.keyfns(TR, 2); C, Fs, Fe = MC.calibrate(TR, kE, kS)
        gen = lambda PP, s: MC.gen(PP, C, kE, kS, Fs, Fe, s)
        oa = pc(A); ea = Counter()
        for s in range(10): ea.update(pc(gen(A, 100 + s)))
        ea = {k: v / 10 for k, v in ea.items()}
        top = sorted([p for p in oa if oa[p] >= 5], key=lambda p: -(oa[p] - ea.get(p, 0)))[:10]
        exc = {p: oa[p] - ea.get(p, 0) for p in set(oa) | set(ea)}; pos = sum(v for v in exc.values() if v > 0)
        oh = pc(H); sims = [pc(gen(H, 5000 + s)) for s in range(200)]; null = np.array([sum(c[p] for p in top) for c in sims]); O = sum(oh[p] for p in top)
        r[f"choose{d}"] = dict(pairs=[" ".join(p) for p in top], top10_share_of_positive_excess=float(sum(exc[p] for p in top) / pos),
                               O=O, null_mean=float(null.mean()), z=float((O - null.mean()) / null.std()),
                               per_pair={" ".join(p): [oh[p], round(float(np.mean([c[p] for c in sims])), 1)] for p in top})
        print(nm, "choose on half", d, json.dumps(r[f"choose{d}"]), flush=True)
    z = [r[f"choose{d}"]["z"] for d in (0, 1)]
    r["verdict"] = "fixed formula pairs" if min(z) > 3 else "diffuse" if max(z) < 2 else "partial"; out[nm] = r; print(nm, r["verdict"], flush=True)
json.dump(out, open(D / "out_dense_b_pairs.json", "w"), indent=1)
