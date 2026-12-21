"""Pre-registered follow-ups (NOTES.md): (i) VMS minus per-type 2g model, S9adj-page within each type, 50 null reps, page bootstrap over
held-out pages pooled across folds; (ii) empirical null (200 reorderings) for the B-pair replication sums. -> data/out_minimal_order_followups.json"""
import sys, json, pathlib, zlib, random
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_checks as MC, minimal_order_types as MT, minimal_order_bpairs as MB
from vms.battery import _mi
OWN = MC.OWN
def s9p(P, reps, seed=0):
    prs = [(k, a, b) for k, v in P.items() for l in v for a, b in zip(l, l[1:]) if len(a) > 2 and len(b) > 2]
    top = {w for w, _ in Counter([a for _, a, _ in prs] + [b for _, _, b in prs]).most_common(50)}; f = lambda w: w if w in top else "UNK"
    real = _mi([(f(a), f(b)) for _, a, b in prs]); rng = random.Random(seed); by = {}
    for i, (k, _, _) in enumerate(prs): by.setdefault(k, []).append(i)
    sh = []
    for _ in range(reps):
        rs = [None] * len(prs)
        for idx in by.values():
            vals = [prs[i][2] for i in idx]; rng.shuffle(vals)
            for i, v in zip(idx, vals): rs[i] = v
        sh.append(_mi([(f(a), f(b)) for (_, a, _), b in zip(prs, rs)]))
    return real - float(np.mean(sh))
if __name__ == "__main__":
    T, _ = MT.page_types(OWN); MODEL = {s: {} for s in range(6)}; out = {"pairs": {}}
    for fold in range(3):
        HELD = {k: v for k, v in OWN.items() if zlib.crc32(k.encode()) % 3 == fold}; TRAIN = {k: v for k, v in OWN.items() if k not in HELD}
        for j in range(2):
            TR = {k: v for k, v in TRAIN.items() if T[k] == j}; HE = {k: v for k, v in HELD.items() if T[k] == j}
            kE, kS = MC.keyfns(TR, 2); C, Fs, Fe = MC.calibrate(TR, kE, kS)
            for s in range(6): MODEL[s].update(MC.gen(HE, C, kE, kS, Fs, Fe, s))
            if j == 1:   # (ii) same selection as minimal_order_bpairs (same calibration seeds, same expectation seeds)
                ex = lambda P: {k: v / 10 for k, v in sum((MB.pc(MC.gen(P, C, kE, kS, Fs, Fe, 100 + s)) for s in range(10)), Counter()).items()}
                otr, etr, oh = MB.pc(TR), ex(TR), MB.pc(HE); r = {}
                sims = [MB.pc(MC.gen(HE, C, kE, kS, Fs, Fe, 5000 + s)) for s in range(200)]
                for sign, nm in ((1, "over"), (-1, "under")):
                    cand = [p for p in set(otr) | set(etr) if (otr[p] >= 5 if sign > 0 else etr.get(p, 0) >= 5)]
                    top = sorted(cand, key=lambda p: -sign * (otr[p] - etr.get(p, 0)))[:10]
                    O = sum(oh[p] for p in top); null = np.array([sum(c[p] for p in top) for c in sims])
                    p_hi = float((null >= O).mean()); p_lo = float((null <= O).mean())
                    r[nm] = {"O": O, "null_mean": float(null.mean()), "null_sd": float(null.std()), "p_ge": p_hi, "p_le": p_lo, "z_emp": float((O - null.mean()) / null.std())}
                    sb = top if nm == "over" else []
                    if ("shedy", "qokaiin") in top: r[nm]["shedy_qokaiin"] = [oh[("shedy", "qokaiin")], float(np.mean([c[("shedy", "qokaiin")] for c in sims]))]
                out["pairs"][fold] = r; print("fold", fold, r, flush=True)
    keys = sorted(OWN)
    for j in range(2):
        pk = [k for k in keys if T[k] == j]
        V = s9p({k: OWN[k] for k in pk}, 50); M = float(np.mean([s9p({k: MODEL[s][k] for k in pk}, 50, seed=s) for s in range(6)]))
        rng = np.random.default_rng(j); bd = []
        for b in range(200):
            sel = [pk[i] for i in rng.integers(0, len(pk), len(pk))]
            Vb = s9p({f"{k}#{i}": OWN[k] for i, k in enumerate(sel)}, 5, seed=b); s = b % 6
            Mb = s9p({f"{k}#{i}": MODEL[s][k] for i, k in enumerate(sel)}, 5, seed=b); bd.append(Vb - Mb)
        out[f"type{j}"] = {"VMS": V, "model": M, "resid": V - M, "resid_se": float(np.std(bd)), "frac": (V - M) / V}
        print(f"type{j}", out[f"type{j}"], flush=True)
    json.dump(out, open(D / "out_minimal_order_followups.json", "w"), indent=1)
