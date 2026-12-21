"""Pre-registered (NOTES 2026-11-22): v2 of the cache process with head|tail chunks, cross-word tail->head coupling and combinatorial coinage.
Fitted on even own-OCR pages, scored on odd pages. -> data/out_chunk_process.json"""
import sys, json, random, pathlib, itertools, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery
import key_invariant as KI
import cache_process as CP
TR, TE, REF_TR, REF_TE = CP.TR, CP.TE, CP.REF_TR, CP.REF_TE
trw = [w for v in TR.values() for l in v for w in l]
pc = collections.Counter(w[:k] for w in trw for k in range(1, 5) if len(w) > k)
H = {p for p, _ in pc.most_common(40)}
def split(w):
    for k in (4, 3, 2, 1):
        if len(w) > k and w[:k] in H: return w[:k], w[k:]
    return w, ""
HEADS = [split(w)[0] for w in trw]; TAILS = [split(w)[1] for w in trw]
T_GIVEN_H = collections.defaultdict(list); H_AFTER_T = collections.defaultdict(list); W_AFTER_T = collections.defaultdict(list)
for h, t in zip(HEADS, TAILS): T_GIVEN_H[h].append(t)
for v in TR.values():
    for l in v:
        for a, c in zip(l, l[1:]): ta = split(a)[1]; H_AFTER_T[ta].append(split(c)[0]); W_AFTER_T[ta].append(c)
def gen(P, seed, shape):
    cp, b, q, m = P; rng = random.Random(seed); out = {}
    for k, v in shape.items():
        page, pg = [], []
        for l in v:
            line = []
            for _ in range(len(l)):
                prevt = split(line[-1])[1] if line else None
                cond = prevt is not None and rng.random() < b
                if pg and rng.random() < cp: w = rng.choice(pg)
                elif rng.random() >= q:
                    w = rng.choice(W_AFTER_T[prevt]) if cond and W_AFTER_T.get(prevt) else rng.choice(trw)
                else:
                    h = rng.choice(H_AFTER_T[prevt]) if cond and H_AFTER_T.get(prevt) else rng.choice(HEADS)
                    t = rng.choice(T_GIVEN_H[h]) if rng.random() < m and T_GIVEN_H.get(h) else rng.choice(TAILS)
                    w = h + t
                line.append(w); pg.append(w)
            page.append(line)
        out[k] = page
    return out
def job(P): st = battery(gen(P, 0, TR), seed=0); f, ok = CP.fit(st, REF_TR); return P, f, ok, {n: st[n] for n in KI.INV}
def test(P):
    S = [battery(gen(P, s, TE), seed=s) for s in (1, 2, 3)]; st = {n: float(np.mean([x[n] for x in S])) for n in KI.INV}; f, ok = CP.fit(st, REF_TE); return P, f, ok, st
if __name__ == "__main__":
    grid = list(itertools.product((0, .1, .2), (0, .3, .6, .9), (.2, .4, .6), (.5, .8, 1)))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, grid))
    res.sort(key=lambda r: r[1])
    with ProcessPoolExecutor(5) as ex: te = list(ex.map(test, [r[0] for r in res[:5]]))
    print(f"{'':30s} " + " ".join(f"{n.split('_')[0]:>7s}" for n in KI.INV))
    print(f"{'train pages (ref)':30s} " + " ".join(f"{REF_TR[n]:7.3f}" for n in KI.INV)); print(f"{'test pages (ref)':30s} " + " ".join(f"{REF_TE[n]:7.3f}" for n in KI.INV))
    print("best on train:"); [print(f"  cp,b,q,m={r[0]} fit {r[1]:.2f} {len(r[2])}/6 " + " ".join(f"{r[3][n]:7.3f}" for n in KI.INV)) for r in res[:8]]
    print("held-out (odd pages, 3 seeds):"); [print(f"  cp,b,q,m={r[0]} {len(r[2])}/6 " + " ".join((f"{r[3][n]:7.3f}" + ('' if n in r[2] else '*')).rjust(8) for n in KI.INV) + f"  S12 in [1.04,1.26]: {1.04 <= r[3]['S12_sameline_ratio'] <= 1.26}") for r in te]
    json.dump(dict(heads=sorted(H), grid=[dict(P=r[0], fit=r[1], inside=r[2], stats=r[3]) for r in res], heldout=[dict(P=r[0], fit=r[1], inside=r[2], stats=r[3]) for r in te]),
              open(D / "out_chunk_process.json", "w"), indent=1)
