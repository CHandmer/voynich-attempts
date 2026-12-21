"""POST-HOC v3: page-specific vocabulary (Dirichlet-reweighted unigram per page, concentration alpha) instead of a
uniform copy cache; pure (slot, prev-last-glyph) conditioning with backoff to slot when the context has < 20 tokens.
alpha fitted on TRAIN S11; scored on held-out with the shootout battery/rules. Ablations as in v2."""
import sys, json, pathlib, random, math
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shootout as S
from minimal_model import slot, C, CS, REDUP
from vms.battery import battery, NAMES
V = list(S.UNI); VI = {w: i for i, w in enumerate(V)}; P = np.array([S.UNI[w] for w in V], float); P /= P.sum()
def ctx_arrays(cnt):
    ws = list(cnt); return np.array([VI[w] for w in ws]), np.array([cnt[w] for w in ws], float)
CA = {k: ctx_arrays(v) for k, v in C.items()}; CSA = {k: ctx_arrays(v) for k, v in CS.items()}; UA = ctx_arrays(S.UNI)
def gen(shape, seed, alpha=300.0, use_slot=True, use_glyph=True, use_page=True, redup=REDUP):
    rng = random.Random(seed); nrng = np.random.default_rng(seed); out = {}
    for k, lens in shape:
        mult = nrng.gamma(alpha * P + 1e-12) / (alpha * P) if use_page else None  # page weight / global prob (mean 1)
        page = []
        for n in lens:
            line = []
            for i in range(n):
                if i and rng.random() < redup: line.append(line[-1]); continue
                sl = slot(i, n) if use_slot else None
                arr = None
                if use_glyph and i:
                    key = (sl, line[-1][-1]) if use_slot else None
                    if key in CA and CA[key][1].sum() >= 20: arr = CA[key]
                if arr is None: arr = CSA[sl] if use_slot else UA
                idx, w = arr
                if use_page: w = w * mult[idx]
                w = w / w.sum(); line.append(V[idx[int(np.searchsorted(np.cumsum(w), rng.random()))]])
            page.append(line)
        out[k] = page
    return out
if __name__ == "__main__":
    train_shape = [(k, [len(l) for l in v]) for k, v in S.TRAIN.items()]
    tgt = battery(S.TRAIN); best = None
    for a in (30, 100, 300, 1000, 3000):
        b = battery(gen(train_shape, 0, alpha=a))
        err = abs(b["S11_local_repeat"] - tgt["S11_local_repeat"])
        print(f"alpha {a}: train S11 {b['S11_local_repeat']:.2f} (target {tgt['S11_local_repeat']:.2f}), hapax {b['S3_hapax']:.3f} (target {tgt['S3_hapax']:.3f})", flush=True)
        if best is None or err < best[0]: best = (err, a)
    ALPHA = best[1]; print("chosen alpha", ALPHA)
    res = json.load(open(R / "data/out_shootout.json")); ref, se, A, B = res["reference"], res["ref_se"], res["A"], res["B"]
    variants = {"G7 full": {}, "G7 − slot": dict(use_slot=False), "G7 − glyph conditioning": dict(use_glyph=False),
                "G7 − page vocabulary": dict(use_page=False), "G7 − reduplication": dict(redup=0.0)}
    out = {}
    for name, kw in variants.items():
        kw = {"alpha": ALPHA, **kw}
        runs = [battery(gen(S.shape(random.Random(s)), s, **kw), seed=s) for s in range(3)]
        mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
        tol = {n: max(2 * math.sqrt(se[n] ** 2 + sd[n] ** 2), abs(A[n] - B[n]) / 2) for n in NAMES}
        passed = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
        out[name] = dict(mean=mean, passed=passed, score=sum(passed.values()), params=kw)
        print(f"{name:26s} {sum(passed.values())}/12  " + " ".join(f"{n.split('_')[0]}={mean[n]:.3f}{'' if passed[n] else '✗'}" for n in NAMES), flush=True)
    json.dump(dict(alpha=ALPHA, variants=out), open(R / "data/out_minimal_model_v3.json", "w"), indent=1)
