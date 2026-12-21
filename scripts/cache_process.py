"""Pre-registered (NOTES 2026-11-22): 4-parameter cache/bigram/coinage word process; which parameters reach the six word-identity
statistics? Fitted on even own-OCR pages, scored on odd pages. -> data/out_cache_process.json"""
import sys, json, random, pathlib, itertools, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery
import key_invariant as KI
from genre_wordorder import OWN
KEYS = sorted(OWN); TR = {k: OWN[k] for k in KEYS[::2]}; TE = {k: OWN[k] for k in KEYS[1::2]}
trw = [w for v in TR.values() for l in v for w in l]
UNI = list(trw)
BIG = collections.defaultdict(list)
for v in TR.values():
    for l in v:
        for a, c in zip(l, l[1:]): BIG[a].append(c)
TRI = collections.defaultdict(list)
for w in trw:
    s = "^^" + w + "$"
    for i in range(2, len(s)): TRI[s[i - 2:i]].append(s[i])
def coin(rng):
    s = "^^"
    while True:
        c = rng.choice(TRI[s[-2:]])
        if c == "$" or len(s) > 14: return s[2:] or rng.choice(UNI)
        s += c
def gen(P, seed, shape):
    cl, cp, b, q = P; rng = random.Random(seed); out = {}
    for k, v in shape.items():
        page, pg = [], []
        for l in v:
            line = []
            for _ in range(len(l)):
                r = rng.random()
                if line and r < cl: w = rng.choice(line)
                elif pg and rng.random() < cp: w = rng.choice(pg)
                elif line and rng.random() < b and BIG.get(line[-1]): w = rng.choice(BIG[line[-1]])
                elif rng.random() < q: w = coin(rng)
                else: w = rng.choice(UNI)
                line.append(w); pg.append(w)
            page.append(line)
        out[k] = page
    return out
REF_TR = battery(TR, seed=0); REF_TE = battery(TE, seed=0)
def fit(st, ref): return sum(min(abs(st[n] - ref[n]) / KI.TOL[n], 5) for n in KI.INV), [n for n in KI.INV if abs(st[n] - ref[n]) <= KI.TOL[n]]
def job(P): st = battery(gen(P, 0, TR), seed=0); f, ok = fit(st, REF_TR); return P, f, ok, {n: st[n] for n in KI.INV}
def test(P):
    S = [battery(gen(P, s, TE), seed=s) for s in (1, 2, 3)]; st = {n: float(np.mean([x[n] for x in S])) for n in KI.INV}; f, ok = fit(st, REF_TE); return P, f, ok, st
if __name__ == "__main__":
    grid = list(itertools.product((0, .02, .05, .1), (0, .05, .1, .2, .3), (0, .1, .2, .4), (0, .2, .4)))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, grid))
    res.sort(key=lambda r: r[1])
    with ProcessPoolExecutor(5) as ex: te = list(ex.map(test, [r[0] for r in res[:5]]))
    print(f"{'':26s} " + " ".join(f"{n.split('_')[0]:>7s}" for n in KI.INV))
    print(f"{'train pages (ref)':26s} " + " ".join(f"{REF_TR[n]:7.3f}" for n in KI.INV)); print(f"{'test pages (ref)':26s} " + " ".join(f"{REF_TE[n]:7.3f}" for n in KI.INV))
    print("best on train:"); [print(f"  cl,cp,b,q={r[0]} fit {r[1]:.2f} {len(r[2])}/6 " + " ".join(f"{r[3][n]:7.3f}" for n in KI.INV)) for r in res[:8]]
    print("held-out (odd pages, 3 seeds):"); [print(f"  cl,cp,b,q={r[0]} {len(r[2])}/6 " + " ".join((f"{r[3][n]:7.3f}" + ('' if n in r[2] else '*')).rjust(8) for n in KI.INV)) for r in te]
    json.dump(dict(ref_train={n: REF_TR[n] for n in KI.INV}, ref_test={n: REF_TE[n] for n in KI.INV}, grid=[dict(P=r[0], fit=r[1], inside=r[2], stats=r[3]) for r in res],
                   heldout=[dict(P=r[0], fit=r[1], inside=r[2], stats=r[3]) for r in te]), open(D / "out_cache_process.json", "w"), indent=1)
