"""Diagnostic for the failed climb (2026-12-11): can the policy propose the true word? Token-weighted share of mapped types whose true word is
(a) in the LM's 2,000-word vocabulary, (b) in the policy's top-4 / top-20 when every OTHER entry is set to the truth (best case), (c) same from the rank start."""
import sys, json, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD
out = {}
for spec, lmspec in [("fresh:ita", "Italian"), ("fresh:frm", "French"), ("fresh:enm", "English"), ("fresh:lat", "Latin")]:
    P, truth = MD.plant(spec, "one-to-one", 5); fit, held = MD.split(P); lm = MD.LM(MD.lm_tokens(lmspec)); V = MD.V
    fc = collections.Counter(w for l in fit for w in l); types = [w for w, c in fc.most_common() if c >= 10]; ti = {w: i for i, w in enumerate(types)}; n = len(types)
    pc = collections.Counter((ti[a], ti[b]) for l in fit for a, b in zip(l, l[1:]) if a in ti and b in ti)
    right = [[] for _ in range(n)]; left = [[] for _ in range(n)]; selfc = np.zeros(n)
    for (a, b), c in pc.items():
        if a == b: selfc[a] += c
        else: right[a].append((b, c)); left[b].append((a, c))
    ucount = np.zeros(n)
    for l in fit:
        for j, w in enumerate(l):
            if w in ti and not (j > 0 and l[j - 1] in ti): ucount[ti[w]] += 1
    nt = np.array([fc[t] for t in types], float); lu = np.log2(lm.uni); L = lm.L; g = lambda x: np.where(x > 0, x * np.log2(np.maximum(x, 1e-300)), 0.0)
    def rank_of_truth(f, t):
        x = lm.ix.get(truth[types[t]])
        if x is None: return None
        N = np.bincount(f, weights=nt, minlength=V); N[f[t]] -= nt[t]
        s = selfc[t] * lm.diag + ucount[t] * lu - (g(N + nt[t]) - g(N))
        for u, c in right[t]: s = s + c * L[:, f[u]]
        for u, c in left[t]: s = s + c * L[f[u], :]
        return int((s > s[x]).sum())
    ftrue = np.array([lm.ix.get(truth[t], 0) for t in types]); frank = np.minimum(np.arange(n), V - 1)
    w = nt / nt.sum(); res = {"in_vocab": float(sum(w[i] for i in range(n) if truth[types[i]] in lm.ix))}
    for nm, f in (("truth_context", ftrue), ("rank_start", frank)):
        rk = [rank_of_truth(f, i) for i in range(n)]
        res[nm] = {f"top{k}": round(float(sum(w[i] for i in range(n) if rk[i] is not None and rk[i] < k)), 3) for k in (1, 4, 20, 100)}
    out[spec] = res; print(spec, res, flush=True)
json.dump(out, open(MD.R / "reports/climb_diag.json", "w"), indent=1)
