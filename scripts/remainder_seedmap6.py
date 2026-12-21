"""Advisor checks (2026-12-14), val HALF A, saved arrays: (a) the 12-03 two-sided map with CP6 (B = CP6 - mean single seed, per cell);
(b) a cross-validated per-word split: rank words by CP6 - seeds{0,1}, measure CP6 - seeds{2,3} there, and swap. -> reports/remainder_seedmap6.json"""
import sys, json, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); e = G.stream(P["val"]); S = e[0]
Sd = np.array([np.load(D / f"glm_seed_big4_s{s}_val.npy") for s in range(4)], float); c6 = np.load(D / "glm_cp6_val_bits.npy").astype(float)
tr = Counter(); te = G.stream(P["train"])
for a, n, c, pi in te[2]: tr[te[0][a:a + n - 1]] += 1
band = lambda k: "0" if k == 0 else "1-2" if k <= 2 else "3-9" if k <= 9 else "10+"
W = []; pp = None
for a, n, c, pi in e[2]:
    if pi != pp: onpage = set(); pp = pi
    w = S[a:a + n - 1]; rep = w in onpage; onpage.add(w)
    if pi % 2 or np.isnan(Sd[:, a:a + n]).any(): continue
    W.append(dict(pi=pi, c6=c6[a:a + n].sum(), s=Sd[:, a:a + n].sum(1), freq=band(tr[w]), rep="repeat" if rep else "new", cls=c, lf=S[a + n - 1] == "\n", n=n - 1))
N = len(W); res = {"n_words": N}
def boot(vals, pis, B=2000):
    vals, pis = np.array(vals), np.array(pis); up = np.unique(pis); by = {p: vals[pis == p] for p in up}; rng = np.random.default_rng(0)
    return [float(np.percentile([np.concatenate([by[p] for p in rng.choice(up, len(up))]).sum() / N for _ in range(B)], q)) for q in (2.5, 97.5)]
Bw = np.array([w["c6"] - w["s"].mean() for w in W]); pis = [w["pi"] for w in W]
res["B_total"] = float(Bw.mean())
cells = {}
for key in ("freq", "rep", "cls", "lf"):
    for v in sorted({str(w[key]) for w in W}):
        m = np.array([str(w[key]) == v for w in W]); cells[f"{key}={v}"] = dict(n=int(m.sum()), B=float(Bw[m].sum() / N), ci=boot(np.where(m, Bw, 0), pis))
res["cells"] = cells
# (b) cross-validated split
d01 = np.array([w["c6"] - w["s"][:2].mean() for w in W]); d23 = np.array([w["c6"] - w["s"][2:].mean() for w in W])
cv = {}
for name, sel, mea in (("rank01_measure23", d01, d23), ("rank23_measure01", d23, d01)):
    q = np.quantile(sel, [1 / 3, 2 / 3]); t = np.digitize(sel, q)
    cv[name] = {f"tertile{k}": dict(n=int((t == k).sum()), mean_selector=float(sel[t == k].mean()), mean_measured=float(mea[t == k].mean())) for k in range(3)}
    cv[name]["contrib_top_tertile_bits_per_word"] = float(mea[t == 2].sum() / N)
res["cv_split"] = cv; res["corr_d01_d23"] = float(np.corrcoef(d01, d23)[0, 1])
# reference: the same split between two seed pairs WITHOUT CP6 (seed0 - seed1 vs seed2 - seed3) -> what pure seed noise gives
n01 = np.array([w["s"][0] - w["s"][1] for w in W]); n23 = np.array([w["s"][2] - w["s"][3] for w in W]); res["corr_seednoise"] = float(np.corrcoef(n01, n23)[0, 1])
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/remainder_seedmap6.json", "w"), indent=1)
