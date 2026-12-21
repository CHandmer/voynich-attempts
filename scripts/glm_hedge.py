"""Registered 2026-12-14 (NOTES): CP6 mixed with its line-tier and word2-tier GLMs on in-word positions; EM weights cross-fitted by page on val half A."""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); e = G.stream(P["val"]); S = e[0]
comp = [np.load(D / f) for f in ("glm_cp6_val_bits.npy", "glm_tier_glm_line_val.npy", "glm_tier_glm_word2_val.npy")]
pr = np.stack([2.0 ** -c for c in comp])   # (3, T) probability of the true char
spA = [s for s in e[2] if s[3] % 2 == 0]; pages = sorted({s[3] for s in spA}); fold = {p: i % 2 for i, p in enumerate(pages)}
inword = np.zeros(len(S), bool)
for a, n, c, pi in e[2]: inword[a:a + n - 1] = True
def em(idx, it=200):
    w = np.ones(3) / 3
    for _ in range(it):
        r = w[:, None] * pr[:, idx]; r /= r.sum(0, keepdims=True); w = r.mean(1)
    return w
pos = {f: np.concatenate([np.arange(a, a + n) for a, n, c, pi in spA if fold[pi] == f]) for f in (0, 1)}
hedge = comp[0].copy(); W = {}
for f in (0, 1):
    fit = pos[1 - f][inword[pos[1 - f]]]; w = em(fit); W[f] = w.round(4).tolist()
    ev = pos[f][inword[pos[f]]]; hedge[ev] = -np.log2((w[:, None] * pr[:, ev]).sum(0))
spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
res = dict(weights_by_fold=W, cp6=G.per_word(comp[0], spA)[0], hedge=G.per_word(hedge, spA)[0])
res["gain"] = res["cp6"] - res["hedge"]; res["ci95"] = G.boot_diff(hedge, comp[0], spAX, "X"); res["banked"] = res["ci95"][0] > 0
print(json.dumps(res)); json.dump(res, open(R / "reports/glm_hedge.json", "w"), indent=1)
