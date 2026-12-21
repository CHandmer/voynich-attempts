"""Gate for building a label detector (NOTES 2026-11-20): planted-control power of the v3b labels-vs-drawings design as a function of label count,
by subsampling the 654 v3b labels. -> data/out_labels_ceiling_power.json"""
import json, sys, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import labels_objects as LO, labels_v3 as V3, labels_v3b as B
from sklearn.cluster import KMeans
L = [l for l in V3.labels() if B.keep(l)]; F, frac = B.patches(L); ok = frac >= 0.35; L = [l for l, o in zip(L, ok) if o]; F = F[ok]; N = len(L); print(N, "labels", flush=True)
sc = np.array([l["scan"] for l in L]); cl = np.array([LO.clus[s] for s in sc]); lf = np.array([LO.leaf(s) for s in sc]); fol = [set(LO.pages[s]["folios"]) for s in sc]
src = np.array([l["src"] for l in L]); words = [l["word"] for l in L]; ln = np.array([min(len(w.replace(".", "")), 8) // 2 for w in words]); vocab = sorted(set(words))
out = {}
for n in (200, 330, 490, N):
    for q in (0.5, 0.3):
        hits = []
        for rep in range(20):
            r2 = np.random.default_rng(1000 + rep); idx = np.sort(r2.choice(N, n, replace=False)) if n < N else np.arange(N)
            Fi = F[idx]; I = Fi @ Fi.T; s_, c_, l_ = sc[idx], cl[idx], lf[idx]; fo = [fol[i] for i in idx]
            nofol = np.array([[not (fo[i] & fo[j]) for j in range(n)] for i in range(n)])
            base = (s_[:, None] != s_[None, :]) & (l_[:, None] != l_[None, :]) & nofol & (c_[:, None] == c_[None, :]) & np.triu(np.ones((n, n), bool), 1)
            strata = np.array([f"{c}:{x // 6}:{s}:{b}" for c, x, s, b in zip(c_, l_, src[idx], ln[idx])])
            km = KMeans(max(2, n // 3), n_init=2, random_state=rep).fit(Fi); cw = {c: r2.choice(vocab) for c in range(km.n_clusters)}
            noisy = lambda w: "".join(r2.choice(list("acdehiklnoqrsty")) if r2.random() < 0.2 else ch for ch in w)
            pw = [noisy(cw[c]) if r2.random() < q else r2.choice(vocab) for c in km.labels_]
            hits.append(LO.perm_test(pw, I, base, strata, r2, nperm=300)[1] < 0.01)
        out[f"n{n}_q{q}"] = float(np.mean(hits)); print(f"n={n} q={q}: power {out[f'n{n}_q{q}']:.2f}", flush=True)
json.dump(out, open(D / "out_labels_ceiling_power.json", "w"), indent=1)
