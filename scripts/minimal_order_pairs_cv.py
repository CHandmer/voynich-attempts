"""Post-hoc (advisor): replicate over-represented word pairs. Per fold: fit the calibrated 2-glyph model (B) on TRAIN, pick the top 8 pairs
(original adjacent pairs, both words > 2 glyphs) by z vs 10 model reorderings of TRAIN; then on HELD pages compare observed counts with
10 model reorderings of HELD (model fitted on TRAIN). -> data/out_minimal_order_pairs_cv.json"""
import sys, json, pathlib, zlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import minimal_order_checks as MC
OWN = MC.OWN
def pc(P): return Counter((a, b) for v in P.values() for l in v for a, b in zip(l, l[1:]) if len(a) > 2 and len(b) > 2)
res = {}
for fold in range(3):
    HELD = {k: v for k, v in OWN.items() if zlib.crc32(k.encode()) % 3 == fold}; TRAIN = {k: v for k, v in OWN.items() if k not in HELD}
    kE, kS = MC.keyfns(TRAIN, 2); C, Fs, Fe = MC.calibrate(TRAIN, kE, kS)
    ot = pc(TRAIN); gt = Counter()
    for s in range(10): gt.update(pc(MC.gen(TRAIN, C, kE, kS, Fs, Fe, 300 + s)))
    z = {k: (ot[k] - gt[k] / 10) / np.sqrt(gt[k] / 10 + 1) for k in ot if ot[k] >= 5}
    top = sorted(z, key=lambda k: -z[k])[:8]
    oh = pc(HELD); gh = Counter()
    for s in range(10): gh.update(pc(MC.gen(HELD, C, kE, kS, Fs, Fe, 700 + s)))
    rows = [(f"{a} {b}", round(z[(a, b)], 1), oh[(a, b)], round(gh[(a, b)] / 10, 1)) for a, b in top]
    tot_o = sum(oh[k] for k in top); tot_e = sum(gh[k] / 10 for k in top)
    res[fold] = dict(pairs=rows, held_obs=tot_o, held_exp=tot_e, held_z=(tot_o - tot_e) / np.sqrt(tot_e + 1))
    print(f"fold {fold}: held-out total obs {tot_o} vs model {tot_e:.1f}  (z {(tot_o-tot_e)/np.sqrt(tot_e+1):.1f})")
    for r in rows: print("   train-z", r[1], " pair", r[0], " held obs", r[2], "exp", r[3])
json.dump(res, open(D / "out_minimal_order_pairs_cv.json", "w"), indent=1, default=float)
