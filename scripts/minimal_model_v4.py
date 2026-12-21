"""POST-HOC v4: v3 without explicit reduplication, plus novel words. With probability NU (out-of-vocabulary token rate,
estimated by 6-fold CV *within train pages*), the word is a novel string from a within-word KN 5-gram (train words),
re-sampled until not in the train vocabulary and starting with a glyph drawn from the slot's first-glyph distribution.
Scored on held-out with the shootout rules, plus ablations."""
import sys, json, pathlib, random, math, zlib
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shootout as S, longrange as LR
import minimal_model_v3 as M3
from minimal_model import slot, CS
from vms.battery import battery, NAMES
# OOV rate by 6-fold CV over train pages
keys = sorted(S.TRAIN); folds = [keys[i::6] for i in range(6)]; oov = []
for f in folds:
    rest = set(w for k in keys if k not in f for l in S.TRAIN[k] for w in l)
    toks = [w for k in f for l in S.TRAIN[k] for w in l]; oov.append(sum(w not in rest for w in toks) / len(toks))
NU = float(np.mean(oov)); print("NU (train CV OOV rate)", round(NU, 3), [round(x, 3) for x in oov])
KNW = LR.KN("".join("^" + w + "$" for l in S.TL for w in l), 5); VOC = set(S.UNI)
FG = {sl: Counter({w[0]: c for w, c in cnt.items()}) for sl, cnt in CS.items()}
for sl, cnt in CS.items():
    fg = Counter()
    for w, c in cnt.items(): fg[w[0]] += c
    FG[sl] = fg
def novel(rng, sl):
    for _ in range(50):
        s = "^" + (S.draw(rng, FG[sl]) if sl in FG else "")
        for _ in range(14):
            ps = np.array([KNW.prob(s[-4:], v) for v in KNW.V]); ps /= ps.sum(); c = KNW.V[int(np.searchsorted(np.cumsum(ps), rng.random()))]
            if c == "$": break
            if c != "^": s += c
        w = s[1:]
        if len(w) >= 2 and w not in VOC: return w
    return w
_orig_gen = M3.gen
def gen(shape, seed, nu=NU, **kw):
    rng = random.Random(seed + 999); base = _orig_gen(shape, seed, redup=0.0, **kw)
    for k, ls in base.items():
        for l in ls:
            for i in range(len(l)):
                if rng.random() < nu: l[i] = novel(rng, slot(i, len(l)) if kw.get("use_slot", True) else "q2")
    return base
if __name__ == "__main__":
    res = json.load(open(R / "data/out_shootout.json")); ref, se, A, B = res["reference"], res["ref_se"], res["A"], res["B"]
    alpha = json.load(open(R / "data/out_minimal_model_v3.json"))["alpha"]
    variants = {"G8 full": {}, "G8 − slot": dict(use_slot=False), "G8 − glyph conditioning": dict(use_glyph=False),
                "G8 − page vocabulary": dict(use_page=False), "G8 − novel words": dict(nu=0.0)}
    out = {}
    for name, kw in variants.items():
        kw = {"alpha": alpha, **kw}
        runs = [battery(gen(S.shape(random.Random(s)), s, **kw), seed=s) for s in range(3)]
        mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
        tol = {n: max(2 * math.sqrt(se[n] ** 2 + sd[n] ** 2), abs(A[n] - B[n]) / 2) for n in NAMES}
        passed = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
        out[name] = dict(mean=mean, passed=passed, score=sum(passed.values()), params={k: v for k, v in kw.items()})
        print(f"{name:26s} {sum(passed.values())}/12  " + " ".join(f"{n.split('_')[0]}={mean[n]:.3f}{'' if passed[n] else '✗'}" for n in NAMES), flush=True)
    json.dump(dict(nu=NU, alpha=alpha, variants=out), open(R / "data/out_minimal_model_v4.json", "w"), indent=1)
