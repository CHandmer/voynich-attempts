"""POST-HOC (2026-12-13), follows kober_q2c: the adjacent ending coupling is directional (-edy/-eey before -iin/-ain). Is it adjacency
or drift along the line? Same statistic (q2c, e=3, strata = last unit of word i x first 2 units of word i+L, pairs within 1 edit dropped)
at lag L = 1, 2, 3, against 10 within-line shuffles; plus the y->n / n->y asymmetry at each lag. -> reports/kober_q2d.json"""
import sys, json, random, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import repeat_by_word as RB
from kober import units
from kober_q2 import cmi
from kober_q2c import ed
R = HERE.parents[1]; e, k = 3, 2
def pairs(lines, L):
    for l in lines:
        for w1, w2 in zip(l, l[L:]):
            g1, g2 = units(w1), units(w2)
            if len(g1) >= e + 1 and len(g2) >= e + k and ed(g1, g2) > 1: yield g1, g2
def excess(lines, L, ends, nperm, seed):
    E = {x: i for i, x in enumerate(ends)}; a, b, s = [], [], []; SID = {}
    for g1, g2 in pairs(lines, L):
        a.append(E.get("".join(g1[-e:]), len(ends))); b.append(E.get("".join(g2[-e:]), len(ends))); s.append(SID.setdefault((g1[-1], g2[:k]), len(SID)))
    a, b, s = map(np.array, (a, b, s)); obs = cmi(a, b, s); rng = np.random.default_rng(seed)
    order = np.argsort(s, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(s[order])) + 1); null = []
    for _ in range(nperm):
        bp = b.copy()
        for g in groups: bp[g] = b[rng.permutation(g)]
        null.append(cmi(a, bp, s))
    return obs - float(np.mean(null))
def asym(lines, L):   # log ratio of (y-word then n-word) to (n-word then y-word)
    c = collections.Counter((g1[-1], g2[-1]) for g1, g2 in pairs(lines, L)); return float(np.log((c[("y", "n")] + .5) / (c[("n", "y")] + .5)))
if __name__ == "__main__":
    P = RB.load(R / "data/raw/ZL3b-n.txt"); pages = sorted(P); fitp = set(pages[0::2]); held = [l for p in pages if p not in fitp for l in P[p]]; res = {}
    C = collections.Counter("".join(units(w)[-e:]) for p in fitp for l in P[p] for w in l if len(units(w)) >= e + 1); ends = [x for x, c in C.items() if c >= 20]
    SH = [[random.Random(s).sample(l, len(l)) for l in held] for s in range(10)]
    for L in (1, 2, 3):
        real = excess(held, L, ends, 100, 0); sh = [excess(S, L, ends, 50, i) for i, S in enumerate(SH)]
        ar = asym(held, L); ash = [asym(S, L) for S in SH]
        r = dict(lag=L, excess_real=round(real, 4), excess_shuffled=[round(float(np.mean(sh)), 4), round(float(np.std(sh)), 4)], specific=round(real - float(np.mean(sh)), 4),
                 z=round((real - float(np.mean(sh))) / float(np.std(sh)), 1), yn_ny_logratio=round(ar, 3), shuffled=[round(float(np.mean(ash)), 3), round(float(np.std(ash)), 3)])
        res[f"lag{L}"] = r; print(r, flush=True)
    json.dump(res, open(R / "reports/kober_q2d.json", "w"), indent=1)
