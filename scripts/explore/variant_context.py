"""Registered 2026-12-14 (NOTES): do one-glyph variants share contexts beyond edge-glyph + frequency matched words?"""
import sys, json, collections, pathlib, random
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import repeat_by_word as RB
from kober import units
from kober_q2c import ed
R = HERE.parents[1]
P = RB.load(R / "data/raw/ZL3b-n.txt", gap_split=True); pages = sorted(P)
C = collections.Counter(w for p in pages for l in P[p] for w in l); import os
MINF = int(os.environ.get("VC_MINF", 10)); NEWONLY = os.environ.get("VC_NEWONLY") == "1"
V = [w for w, c in C.items() if c >= MINF]; Vs = set(V)
top = [w for w, _ in C.most_common(300)]; ti = {w: i for i, w in enumerate(top)}; K = len(top) + 2; pi = {p: i for i, p in enumerate(pages)}
N = {w: np.zeros(2 * K) for w in V}; PG = {w: np.zeros(len(pages)) for w in V}
for p in pages:
    for l in P[p]:
        for i, w in enumerate(l):
            if w not in Vs: continue
            a = ti.get(l[i - 1], K - 2) if i > 0 else K - 1; b = ti.get(l[i + 1], K - 2) if i + 1 < len(l) else K - 1
            N[w][a] += 1; N[w][K + b] += 1; PG[w][pi[p]] += 1
cos = lambda x, y: float(x @ y / np.sqrt((x @ x) * (y @ y)))
U = {w: units(w) for w in V}
def op(a, b):
    A, B = U[a], U[b]
    if len(A) == len(B):
        i = next(k for k in range(len(A)) if A[k] != B[k]); pos = "init" if i == 0 else "final" if i == len(A) - 1 else "mid"
        return "sub " + "<->".join(sorted((A[i], B[i]))) + " " + pos
    S, L = (A, B) if len(A) < len(B) else (B, A)
    i = next((k for k in range(len(S)) if S[k] != L[k]), len(S)); pos = "init" if i == 0 else "final" if i == len(L) - 1 else "mid"
    return "indel " + L[i] + " " + pos
byedge = collections.defaultdict(list)
for w in V: byedge[(U[w][0], U[w][-1])].append(w)
rng = random.Random(0); rows = []
for i, a in enumerate(V):
    for b in V[i + 1:]:
        if abs(len(U[a]) - len(U[b])) > 1 or ed(U[a], U[b]) != 1: continue
        if NEWONLY and C[a] >= 10 and C[b] >= 10: continue
        for x, y in ((a, b), (b, a)):
            cand = [c for c in byedge[(U[y][0], U[y][-1])] if c not in (x, y) and 0.7 <= C[c] / C[y] <= 1.43 and ed(U[x], U[c]) >= 3]
            if not cand: continue
            cs = rng.sample(cand, min(5, len(cand)))
            rows.append(dict(a=x, b=y, op=op(x, y), eL=cos(N[x][:K], N[y][:K]) - np.mean([cos(N[x][:K], N[c][:K]) for c in cs]), eR=cos(N[x][K:], N[y][K:]) - np.mean([cos(N[x][K:], N[c][K:]) for c in cs]), eN=cos(N[x], N[y]) - np.mean([cos(N[x], N[c]) for c in cs]), eP=cos(PG[x], PG[y]) - np.mean([cos(PG[x], PG[c]) for c in cs])))
def cboot(rs, key, B=2000):
    by = collections.defaultdict(list)
    for r in rs: by[r["a"]].append(r[key])
    ks = list(by); g = np.random.default_rng(0); m = []
    for _ in range(B):
        s = g.choice(len(ks), len(ks)); v = [x for j in s for x in by[ks[j]]]; m.append(np.mean(v))
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]
res = dict(n_types=len(V), n_pair_rows=len(rows), excess_N=round(float(np.mean([r["eN"] for r in rows])), 4), ci_N=cboot(rows, "eN"),
           excess_L=round(float(np.mean([r["eL"] for r in rows])), 4), excess_R=round(float(np.mean([r["eR"] for r in rows])), 4), excess_P=round(float(np.mean([r["eP"] for r in rows])), 4), ci_P=cboot(rows, "eP"))
by = collections.defaultdict(list)
for r in rows: by[r["op"]].append(r)
res["by_op"] = sorted([dict(op=k, n=len(v), eL=round(float(np.mean([r["eL"] for r in v])), 3), ciL=cboot(v, "eL", 500), eR=round(float(np.mean([r["eR"] for r in v])), 3), ciR=cboot(v, "eR", 500), eN=round(float(np.mean([r["eN"] for r in v])), 3), ciN=cboot(v, "eN", 500), eP=round(float(np.mean([r["eP"] for r in v])), 3),
                            ex=[f'{r["a"]}/{r["b"]}' for r in v[:3]]) for k, v in by.items() if len(v) >= (10 if NEWONLY else 15)], key=lambda d: -d["eN"])
for cls, sgn in (("init", 1), ("final", -1)):
    rr = [dict(r, d=sgn * (r["eR"] - r["eL"])) for r in rows if r["op"].startswith("indel") and r["op"].endswith(cls)]
    res["pooled_" + cls] = dict(n=len(rr), mean=round(float(np.mean([r["d"] for r in rr])), 4), ci=cboot(rr, "d")) if rr else None
res["by_op"] = [d for d in res["by_op"] if d["n"] >= 10]
print(json.dumps({k: v for k, v in res.items() if k != "by_op"})); [print(d) for d in res["by_op"]]
json.dump(res, open(R / ("reports/variant_context_confirm.json" if NEWONLY else "reports/variant_context_lr.json" if "--lr" in sys.argv else "reports/variant_context.json"), "w"), indent=1)
