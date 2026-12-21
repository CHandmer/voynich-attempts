"""Pre-registered (NOTES.md): do B-page adjacency pairs replicate across folds? -> data/out_minimal_order_bpairs.json"""
import sys, json, pathlib, zlib, math
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_checks as MC, minimal_order_types as MT
OWN = MC.OWN
def pc(P): return Counter((a, b) for v in P.values() for l in v for a, b in zip(l, l[1:]) if len(a) > 2 and len(b) > 2)
if __name__ == "__main__":
    T, _ = MT.page_types(OWN); B = {k: v for k, v in OWN.items() if T[k] == 1}; res = {}
    for fold in range(3):
        HELD = {k: v for k, v in B.items() if zlib.crc32(k.encode()) % 3 == fold}; TRAIN = {k: v for k, v in B.items() if k not in HELD}
        kE, kS = MC.keyfns(TRAIN, 2); C, Fs, Fe = MC.calibrate(TRAIN, kE, kS)
        def expc(P):
            e = Counter()
            for s in range(10): e.update(pc(MC.gen(P, C, kE, kS, Fs, Fe, 100 + s)))
            return {k: v / 10 for k, v in e.items()}
        otr, etr = pc(TRAIN), expc(TRAIN); oh, eh = pc(HELD), expc(HELD); r = {}
        for sign, nm in ((1, "over"), (-1, "under")):
            cand = [p for p in set(otr) | set(etr) if (otr[p] >= 5 if sign > 0 else etr.get(p, 0) >= 5)]
            top = sorted(cand, key=lambda p: -sign * (otr[p] - etr.get(p, 0)))[:10]
            O = sum(oh[p] for p in top); E = sum(eh.get(p, 0) for p in top); z = (O - E) / math.sqrt(max(E, 1e-9))
            r[nm] = {"pairs": [" ".join(p) for p in top], "O": O, "E": E, "z": z,
                     "per_pair": {" ".join(p): [oh[p], round(eh.get(p, 0), 1)] for p in top}}
            print(f"fold {fold} {nm:5s} O {O} E {E:.1f} z {z:+.2f}  {r[nm]['per_pair']}", flush=True)
        res[fold] = r
    json.dump(res, open(D / "out_minimal_order_bpairs.json", "w"), indent=1)
