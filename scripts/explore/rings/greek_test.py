"""Registered 2026-12-07 (NOTES): Greek-style descending numerals test on f57v ring 1 (Casey's reading) and the f66r column. -> reports/greek_numerals.json"""
import json, random, pathlib
R = pathlib.Path(__file__).resolve().parents[3]
ring1 = ["1 5 2 4 8 ? 3 13 16 9 4 15 2 7 6", "2 4 14 ? 4 1 17 15 11 2 4 3 15 3 1 12 11", "6 4 2"]
key = {"o": 1, "l": 2, "d": 3, "r": 4, "v": 5, "x": 6, "k": 7, "m": 8, "f": 9, "p": 9, "@169": 10, "t": 11, "@170": 13, "@171": 14, "y": 15, "c": 16, "@172": 17}
f66 = "y o s sh y d o f @169 x air d sh y f f y o d s f c @172 x t o @195 l r t o x p d".split()
f66r = [" ".join(str(key[g]) if g in key else "?" for g in f66)]
def runs(lines, r12=False):
    out = []
    for line in lines:
        cur = []
        for t in line.split():
            if t == "?":
                if cur: out.append(cur)
                cur = []
            else:
                v = int(t); v = 12 if (r12 and v == 4) else v; cur.append(v)
        if cur: out.append(cur)
    return out
T = lambda v: v >= 10
def D(rs):
    tu = sum(T(a) and not T(b) for r in rs for a, b in zip(r, r[1:])); ut = sum(not T(a) and T(b) for r in rs for a, b in zip(r, r[1:]))
    return tu - ut, tu, ut
def test(rs, N=100000, seed=7):
    obs = D(rs); vals = [v for r in rs for v in r]; lens = [len(r) for r in rs]; rng = random.Random(seed); ge = 0
    for _ in range(N):
        rng.shuffle(vals); it = iter(vals); sh = [[next(it) for _ in range(n)] for n in lens]; ge += D(sh)[0] >= obs[0]
    return dict(D=obs[0], TU=obs[1], UT=obs[2], pairs=sum(len(r) - 1 for r in rs), p=(ge + 1) / (N + 1))
res = {}
for r12 in (False, True):
    tag = "r=12" if r12 else "r=4"
    a, b = runs(ring1, r12), runs(f66r, r12)
    res[tag] = dict(ring1=test(a), f66r=test(b), pooled=test(a + b))
json.dump(res, open(R / "reports/greek_numerals.json", "w"), indent=1); print(json.dumps(res, indent=1))
