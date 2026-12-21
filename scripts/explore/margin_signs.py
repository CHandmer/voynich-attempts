"""Registered 2026-12-13 (NOTES): margin-only signs. Q1 frame coupling of t/p starts and m/g ends; Q2 do m/g ends go with long lines."""
import sys, json, math, pathlib, collections
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
from gap_starts import parse
from kober import units
R = HERE.parents[1]
if __name__ == "__main__":
    P = parse(); rows = []
    for p in sorted(P):
        L = [l for l in P[p] if "|" not in l]
        if not L: continue
        med = float(np.median([sum(len(units(w)) for w in l) for l in L]))
        for l in L: rows.append((p, units(l[0])[0] in ("t", "p"), units(l[-1])[-1] in ("m", "g"), sum(len(units(w)) for w in l) / med))
    pg = np.array([r[0] for r in rows]); S = np.array([r[1] for r in rows]); E = np.array([r[2] for r in rows]); RL = np.array([r[3] for r in rows])
    def lor(s, e): a = (s & e).sum() + .5; b = (s & ~e).sum() + .5; c = (~s & e).sum() + .5; d = (~s & ~e).sum() + .5; return math.log(a * d / (b * c))
    def dl(m): return float(RL[m].mean() - RL.mean())
    groups = [np.flatnonzero(pg == p) for p in np.unique(pg)]; rng = np.random.default_rng(0)
    obs = dict(lor=lor(S, E), end_len=dl(E), start_len=dl(S)); null = collections.defaultdict(list)
    for _ in range(2000):
        Ep = E.copy(); Sp = S.copy()
        for g in groups: Ep[g] = E[rng.permutation(g)]; Sp[g] = S[rng.permutation(g)]
        null["lor"].append(lor(S, Ep)); null["end_len"].append(dl(Ep)); null["start_len"].append(dl(Sp))
    res = dict(n_lines=len(rows), n_start=int(S.sum()), n_end=int(E.sum()), n_both=int((S & E).sum()))
    for k, v in obs.items():
        nv = np.array(null[k]); res[k] = dict(obs=round(v, 4), null=[round(float(nv.mean()), 4), round(float(nv.std()), 4)], p_two=round(float((np.abs(nv - nv.mean()) >= abs(v - nv.mean())).mean()), 4))
    # descriptive: END rate by relative-length quintile
    q = np.quantile(RL, [0, .2, .4, .6, .8, 1]); res["end_rate_by_len_quintile"] = [round(float(E[(RL >= q[i]) & (RL <= q[i + 1])].mean()), 3) for i in range(5)]
    res["start_rate_by_len_quintile"] = [round(float(S[(RL >= q[i]) & (RL <= q[i + 1])].mean()), 3) for i in range(5)]
    print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/margin_signs.json", "w"), indent=1)
