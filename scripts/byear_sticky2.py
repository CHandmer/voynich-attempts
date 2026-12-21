"""Pre-registered (NOTES 2026-11-25): sticky spelling v2 (redraw gives correct spelling w.p. 1-v); d=1 is by-ear. Fit on 6 stats; S2/S11u held out.
-> data/out_byear_sticky2.json. python -I."""
import sys, json, random, itertools, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import port_languages as PL, variant_spelling as VS, byear_sticky as B1
N = PL.N; GRID = list(itertools.product((.2, .35, .5), (.02, .05, .1, .2, .4, .7, 1.0), (2, 3)))
def sticky2(words, P, seed, start):
    v, d, lam = P; r, rho, z = .05, .3, 3; rng = random.Random(seed); src = words[start:start + N]; W = VS.make_writer([src], lam); nw = [1 / (k + 1) for k in range(z)]; cur = {}; out = []; bad = 0
    for w in src:
        if rng.random() < r:
            out.append(f"#N{rng.choices(range(z), nw)[0]}")
            while rng.random() < rho: out.append(f"#N{rng.choices(range(z), nw)[0]}")
        if w not in cur: cur[w] = w
        if rng.random() < d: cur[w] = w if rng.random() >= v else rng.choice(W(w))
        out.append(cur[w]); bad += cur[w] != w
    st = PL.stats_pages(PL.wrapped(out[:N], N)); st["_mis"] = bad / len(src); return st
def held(ws, P):
    H = [sticky2(ws, P, s, N) for s in (1, 2, 3)]; h = {k: float(np.mean([x[k] for x in H])) for k in PL.KEYS + ["_mis"]}
    return dict(best=P, held=h, held_in=PL.inside(h))
def job(name):
    shuf = name.startswith("shuf:"); ws, _ = PL.load(name[5:] if shuf else name); ws = list(ws[:2 * N])
    if shuf: random.Random(0).shuffle(ws)
    tr = [(P, sticky2(ws, P, 0, 0)) for P in GRID]
    Pa = min(tr, key=lambda x: B1.fit6(x[1]))[0]; Pb = min((x for x in tr if x[0][1] == 1.0), key=lambda x: B1.fit6(x[1]))[0]
    return name, dict(full=held(ws, Pa), byear=held(ws, Pb) if Pb != Pa else None)
if __name__ == "__main__":
    langs = json.load(open(PL.D / "out_byear_sticky.json"))["langs"]; names = [x for k in langs for x in (k, "shuf:" + k)]; out = {}
    with ProcessPoolExecutor(2) as ex:
        for k, v in ex.map(job, names):
            out[k] = v; f = v["full"]; print(k, f["best"], len(f["held_in"]), "mis", round(f["held"]["_mis"], 2), "| d=1", None if v["byear"] is None else len(v["byear"]["held_in"]), flush=True)
    json.dump(dict(langs=langs, rows=out), open(PL.D / "out_byear_sticky2.json", "w"), indent=1, default=float)
