"""POST-HOC v2 (after the pre-registered shootout): minimal stochastic description of VMS paragraph text, with
ingredient ablations. Ingredients: slot-dependent word choice (first / interior fifths / last), conditioning on the
previous word's last glyph, page cache (copy a word already used on this page), reduplication.
Cache rate is fitted on TRAIN pages (match S11 of train); scored on held-out with the shootout battery and rules."""
import sys, json, pathlib, random, math
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shootout as S
from vms.battery import battery, NAMES
def slot(i, n):
    if i == 0: return "F"
    if i == n - 1: return "L"
    return "q%d" % min(4, int(5 * (i - 1) / max(1, n - 2)))
C = defaultdict(Counter); CS = defaultdict(Counter)
for l in S.TL:
    for i, w in enumerate(l):
        sl = slot(i, len(l)); CS[sl][w] += 1
        if i: C[(sl, l[i - 1][-1])][w] += 1
pairs = [(a, b) for l in S.TL for a, b in zip(l, l[1:])]; REDUP = sum(a == b for a, b in pairs) / len(pairs)
def gen(shape, seed, use_slot=True, use_glyph=True, cache=0.15, redup=REDUP, lam=0.7):
    rng = random.Random(seed); out = {}
    for k, lens in shape:
        page = []; seen = []
        for n in lens:
            line = []
            for i in range(n):
                sl = slot(i, n) if use_slot else None
                if i and rng.random() < redup: w = line[-1]
                elif i and seen and rng.random() < cache: w = rng.choice(seen)
                else:
                    if use_slot: base = CS[sl]
                    else: base = S.UNI
                    cond = C.get((sl, line[-1][-1])) if (use_glyph and use_slot and i) else None
                    if use_glyph and not use_slot and i:
                        cond = None
                        key = ("ANY", line[-1][-1])
                        if key not in C:
                            for kk, v in list(C.items()):
                                if kk[1] == line[-1][-1]: C[key].update(v)
                        cond = C[key]
                    w = S.draw(rng, cond) if cond and rng.random() < lam else S.draw(rng, base)
                line.append(w)
            page.append(line); seen += line
        out[k] = page
    return out
def _main():
  pass
if __name__ == "__main__":
    # fit cache rate on train pages (shape = train pages, line lengths from train)
    rng0 = random.Random(0); train_shape = [(k, [len(l) for l in v]) for k, v in S.TRAIN.items()]
    s11_train = battery(S.TRAIN)["S11_local_repeat"]; best = None
    for c in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3):
        v = battery(gen(train_shape, 0, cache=c))["S11_local_repeat"]
        print(f"cache {c}: train S11 {v:.2f} (target {s11_train:.2f})", flush=True)
        if best is None or abs(v - s11_train) < best[0]: best = (abs(v - s11_train), c)
    CACHE = best[1]; print("chosen cache", CACHE)
    res = json.load(open(R / "data/out_shootout.json")); ref, se, A, B = res["reference"], res["ref_se"], res["A"], res["B"]
    variants = {"G6 full": dict(), "G6 − slot": dict(use_slot=False), "G6 − glyph conditioning": dict(use_glyph=False),
                "G6 − cache": dict(cache=0.0), "G6 − reduplication": dict(redup=0.0)}
    out = {}
    for name, kw in variants.items():
        kw = {"cache": CACHE, **kw}
        runs = [battery(gen(S.shape(random.Random(s)), s, **kw), seed=s) for s in range(3)]
        mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
        tol = {n: max(2 * math.sqrt(se[n] ** 2 + sd[n] ** 2), abs(A[n] - B[n]) / 2) for n in NAMES}
        passed = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
        out[name] = dict(mean=mean, passed=passed, score=sum(passed.values()), params={k: v for k, v in kw.items()})
        print(f"{name:26s} {sum(passed.values())}/12  " + " ".join(f"{n.split('_')[0]}={mean[n]:.3f}{'' if passed[n] else '✗'}" for n in NAMES), flush=True)
    json.dump(dict(cache=CACHE, redup=REDUP, variants=out), open(R / "data/out_minimal_model.json", "w"), indent=1)
