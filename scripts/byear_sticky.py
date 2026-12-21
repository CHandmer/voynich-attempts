"""Pre-registered (NOTES 2026-11-25): sticky by-ear spelling; fit on 6 stats, S2_zipf and S11u held out as predictions; language vs shuffled twin.
-> data/out_byear_sticky.json. python -I."""
import sys, json, random, itertools, pathlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import port_languages as PL
import variant_spelling as VS
N = PL.N; FIT = ["XC", "XW", "S3_hapax", "S9_top50_mi", "S10_redup", "S12u"]
GRID = list(itertools.product((.02, .05, .1, .2, .4), (2, 3, 5), (0, .05), (0, .3)))
G2 = ["Latin", "English", "German", "Turkish", "Hindi", "Arabic", "Swahili-NT", "Malayalam", "Indonesian", "Russian"]
def sticky(words, P, seed, start):
    d, lam, r, rho = P; z = 3; rng = random.Random(seed); src = words[start:start + N]; W = VS.make_writer([src], lam); nw = [1 / (k + 1) for k in range(z)]; cur = {}; out = []
    for w in src:
        if rng.random() < r:
            out.append(f"#N{rng.choices(range(z), nw)[0]}")
            while rng.random() < rho: out.append(f"#N{rng.choices(range(z), nw)[0]}")
        if w not in cur: cur[w] = w
        if rng.random() < d: cur[w] = rng.choice([w] + W(w))
        out.append(cur[w])
    return PL.stats_pages(PL.wrapped(out[:N], N))
def fit6(st): return sum(min(abs(st[k] - PL.REF[k]) / PL.TOL[k], 5) for k in FIT)
def job(name):
    shuf = name.startswith("shuf:"); ws, _ = PL.load(name[5:] if shuf else name); ws = list(ws[:2 * N])
    if shuf: random.Random(0).shuffle(ws)
    tr = [(P, sticky(ws, P, 0, 0)) for P in GRID]; P, st = min(tr, key=lambda x: fit6(x[1]))
    H = [sticky(ws, P, s, N) for s in (1, 2, 3)]; held = {k: float(np.mean([h[k] for h in H])) for k in PL.KEYS}
    return name, dict(best=P, train=st, train_in=PL.inside(st), held=held, held_in=PL.inside(held))
if __name__ == "__main__":
    O = json.load(open(PL.OUT)); six = [k for k, v in O["byear"].items() if v and len(v["held_in"]) >= 6]
    langs = G2 + [k for k in six if k not in G2]; names = [x for k in langs for x in (k, "shuf:" + k)]
    out = {}
    with ProcessPoolExecutor(2) as ex:
        for k, v in ex.map(job, names):
            out[k] = v; print(k, v["best"], len(v["held_in"]), "S2", "S2_zipf" in v["held_in"], "S11u", "S11u" in v["held_in"], flush=True)
    json.dump(dict(langs=langs, rows=out), open(PL.D / "out_byear_sticky.json", "w"), indent=1, default=float)
