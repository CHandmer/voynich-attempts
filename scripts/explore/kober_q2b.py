"""POST-HOC (2026-12-13), follows kober_q2: the stratum-matched null also fires on within-line-shuffled text (z ~7), i.e. line/page
climate. Here: adjacent-specific excess = excess(real) - mean excess(10 within-line shuffles), boundary strata at depth k = 1 (last unit
of word i, first unit of i+1) and k = 2 (last unit / first 2 units; word i side kept at 1 unit since its ending would otherwise be fixed by the stratum). Held pages. -> reports/kober_q2b.json"""
import sys, json, random, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import repeat_by_word as RB
from kober import units
from kober_q2 import cmi
R = HERE.parents[1]
def excess(lines, e, ends, k, nperm, seed):
    E = {x: i for i, x in enumerate(ends)}; a, b, s = [], [], []; SID = {}
    for l in lines:
        for w1, w2 in zip(l, l[1:]):
            g1, g2 = units(w1), units(w2)
            if len(g1) < e + 1 or len(g2) < e + k: continue
            a.append(E.get("".join(g1[-e:]), len(ends))); b.append(E.get("".join(g2[-e:]), len(ends))); s.append(SID.setdefault((g1[-1], g2[:k]), len(SID)))
    a, b, s = map(np.array, (a, b, s)); obs = cmi(a, b, s); rng = np.random.default_rng(seed)
    order = np.argsort(s, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(s[order])) + 1); null = []
    for _ in range(nperm):
        bp = b.copy()
        for g in groups: bp[g] = b[rng.permutation(g)]
        null.append(cmi(a, bp, s))
    return obs - float(np.mean(null)), len(a)
if __name__ == "__main__":
    P = RB.load(R / "data/raw/ZL3b-n.txt"); pages = sorted(P); fitp = set(pages[0::2]); held = [l for p in pages if p not in fitp for l in P[p]]; res = {}
    for e in (2, 3):
        C = collections.Counter("".join(units(w)[-e:]) for p in fitp for l in P[p] for w in l if len(units(w)) >= e + 1); ends = [x for x, c in C.items() if c >= 20]
        for k in (1, 2):
            real, n = excess(held, e, ends, k, 100, 0)
            sh = [excess([random.Random(s).sample(l, len(l)) for l in held], e, ends, k, 50, s)[0] for s in range(10)]
            r = dict(n_pairs=n, excess_real=round(real, 4), excess_shuffled=[round(float(np.mean(sh)), 4), round(float(np.std(sh)), 4)],
                     adjacent_specific=round(real - float(np.mean(sh)), 4), z_vs_shuffles=round((real - float(np.mean(sh))) / float(np.std(sh)), 1))
            res[f"e{e}_k{k}"] = r; print(e, k, r, flush=True)
    json.dump(res, open(R / "reports/kober_q2b.json", "w"), indent=1)
