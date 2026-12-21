"""Registered 2026-12-06 (NOTES): ring 1 order vs the ring 3 key order. -> reports/ring1_order.json"""
import json, random, pathlib, itertools
R = pathlib.Path(__file__).resolve().parents[3]
L = ["1 5 2 4 8 ? 3 13 16 9 4 15 2 7 6", "2 4 14 ? 4 1 17 15 11 2 4 3 15 3 1 12 11", "6 4 2"]
toks = [l.split() for l in L]
def runs(tk):  # list of runs of ints, broken at '?' and line ends
    out = []
    for line in tk:
        cur = []
        for t in line:
            if t == "?":
                if cur: out.append(cur)
                cur = []
            else: cur.append(int(t))
        if cur: out.append(cur)
    return out
def stats(rs):
    pairs = [(a, b) for r in rs for a, b in zip(r, r[1:])]
    return dict(S1=sum(b == a + 1 for a, b in pairs), S2=sum(abs(b - a) == 1 for a, b in pairs), S3=sum(abs(b - a) for a, b in pairs) / len(pairs), pairs=len(pairs))
rs = runs(toks); obs = stats(rs); vals = [v for r in rs for v in r]; lens = [len(r) for r in rs]
rng = random.Random(20261206); N = 100000; ge1 = ge2 = le3 = 0
for _ in range(N):
    rng.shuffle(vals); it = iter(vals); sh = [[next(it) for _ in range(n)] for n in lens]; s = stats(sh)
    ge1 += s["S1"] >= obs["S1"]; ge2 += s["S2"] >= obs["S2"]; le3 += s["S3"] <= obs["S3"]
res = dict(observed=obs, p_S1=(ge1 + 1) / (N + 1), p_S2=(ge2 + 1) / (N + 1), p_S3=(le3 + 1) / (N + 1), n_numbers=len(vals), runs=rs)
# sensitivity: each 4/12 may flip to maximise S2 (r is ambiguous); null gets the same freedom
def best_flip(rs):
    idx = [(i, j) for i, r in enumerate(rs) for j, v in enumerate(r) if v in (4, 12)]; best = None
    for bits in itertools.product([0, 1], repeat=len(idx)):
        rr = [list(r) for r in rs]
        for (i, j), f in zip(idx, bits):
            if f: rr[i][j] = 16 - rr[i][j]
        s = stats(rr)["S2"]; best = s if best is None or s > best else best
    return best
o2 = best_flip(rs); vals2 = [v for r in rs for v in r]; ge = 0; M = 3000
for _ in range(M):
    rng.shuffle(vals2); it = iter(vals2); sh = [[next(it) for _ in range(n)] for n in lens]; ge += best_flip(sh) >= o2
res["sensitivity_S2_best_r"] = dict(observed=o2, p=(ge + 1) / (M + 1), shuffles=M)
json.dump(res, open(R / "reports/ring1_order.json", "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "runs"}))
