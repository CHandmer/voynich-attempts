"""POST-HOC repair of Kober Q2 (2026-12-13, advisor): the within-line-shuffle null changed the boundary strata, so the conditional MI
was bias-dominated. Here: conditional MI of adjacent endings given the boundary glyph pair, null = permute word-(i+1)'s ending among pairs
in the SAME stratum (sizes and margins exact). Planted control: shuffle words within lines (kills real coupling), then for a share f of
adjacent pairs replace word i+1 by a VMS word with the same first glyph and the same e-ending as word i. -> reports/kober_q2.json"""
import sys, json, math, random, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import repeat_by_word as RB
from kober import units
R = HERE.parents[1]; OUT = R / "reports/kober_q2.json"
def cmi(a, b, s):
    tot = 0.0; n = len(a)
    order = np.argsort(s, kind="stable"); a, b, s = a[order], b[order], s[order]; cuts = np.flatnonzero(np.diff(s)) + 1
    for A, B in zip(np.split(a, cuts), np.split(b, cuts)):
        m = len(A)
        if m < 2: continue
        j = collections.Counter(zip(A.tolist(), B.tolist())); ca = collections.Counter(A.tolist()); cb = collections.Counter(B.tolist())
        tot += sum(k * math.log2(k * m / (ca[x] * cb[y])) for (x, y), k in j.items()) / n
    return tot
def test(lines, e, ends, nperm, seed=0):
    E = {x: i for i, x in enumerate(ends)}; a, b, s = [], [], []; SID = {}
    for l in lines:
        for w1, w2 in zip(l, l[1:]):
            g1, g2 = units(w1), units(w2)
            if len(g1) < e + 1 or len(g2) < e + 1: continue
            a.append(E.get("".join(g1[-e:]), len(ends))); b.append(E.get("".join(g2[-e:]), len(ends))); s.append(SID.setdefault((g1[-1], g2[0]), len(SID)))
    a, b, s = map(np.array, (a, b, s)); obs = cmi(a, b, s); rng = np.random.default_rng(seed); null = []
    order = np.argsort(s, kind="stable"); cuts = np.flatnonzero(np.diff(s[order])) + 1; groups = np.split(order, cuts)
    for _ in range(nperm):
        bp = b.copy()
        for g in groups: bp[g] = b[rng.permutation(g)]
        null.append(cmi(a, bp, s))
    mu, sd = float(np.mean(null)), float(np.std(null)); return dict(n_pairs=len(a), cmi=round(obs, 4), null=[round(mu, 4), round(sd, 4)], excess=round(obs - mu, 4), z=round((obs - mu) / sd, 1))
if __name__ == "__main__":
    P = RB.load(R / "data/raw/ZL3b-n.txt"); pages = sorted(P); fitp = set(pages[0::2]); res = {}
    for e in (2, 3):
        C = collections.Counter("".join(units(w)[-e:]) for p in fitp for l in P[p] for w in l if len(units(w)) >= e + 1); ends = [x for x, c in C.items() if c >= 20]
        held = [l for p in pages if p not in fitp for l in P[p]]; allL = [l for p in pages for l in P[p]]
        r = dict(held=test(held, e, ends, 200), all_pages=test(allL, e, ends, 200)); print(e, r, flush=True)
        # planted control on held lines
        bank = collections.defaultdict(list)
        for l in held:
            for w in l:
                g = units(w)
                if len(g) >= e + 1: bank[(g[0], "".join(g[-e:]))].append(w)
        plant = {}
        for f in (0.0, 0.02, 0.05, 0.10, 0.20):
            zs = []
            for seed in range(3):
                rr = random.Random(seed); L2 = []
                for l in held:
                    l = rr.sample(l, len(l))
                    for i in range(1, len(l)):
                        if rr.random() < f:
                            g1, g2 = units(l[i - 1]), units(l[i])
                            if len(g1) >= e + 1 and len(g2) >= e + 1 and (c := bank.get((g2[0], "".join(g1[-e:])))): l[i] = rr.choice(c)
                    L2.append(l)
                zs.append(test(L2, e, ends, 60, seed)["z"])
            plant[str(f)] = zs; print(" plant", f, zs, flush=True)
        r["planted_z"] = plant; res[f"ending_{e}"] = r
    json.dump(res, open(OUT, "w"), indent=1)
