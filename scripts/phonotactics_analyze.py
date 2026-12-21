"""Registered analysis A-D for the phonotactic survey (NOTES 2026-11-24). Reads data/out_phonotactics_raw.json -> data/out_phonotactics.json"""
import json, pathlib, collections
import numpy as np
from scipy.stats import spearmanr
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
F = ["h2", "fill", "double", "alt", "c3", "ini", "fin", "asym", "block4", "inv", "wlen", "wsd"]
ALPHA = {"Latin", "Cyrillic", "Greek", "Armenian", "Georgian"}
raw = json.load(open(D / "out_phonotactics_raw.json")); L = raw["langs"]; V = raw["vms"]
AL = [x for x in L if x["script"] in ALPHA]
out = dict(n_langs=len(L), n_alpha=len(AL))
# A. readability
rd = {f: float(spearmanr([x["orth"][f] for x in AL], [x["ipa"][f] for x in AL])[0]) for f in F}
readable = [f for f in F if rd[f] >= 0.7]; out["A_spearman"] = rd; out["A_readable"] = readable
# B. per feature
B = {}
for f in F:
    ipa = np.array([x["ipa"][f] for x in L]); orth = np.array([x["orth"][f] for x in AL]); lo, hi = min(ipa.min(), orth.min()), max(ipa.max(), orth.max())
    row = dict(ipa_range=[float(ipa.min()), float(ipa.max())], orth_range=[float(orth.min()), float(orth.max())], ipa_median=float(np.median(ipa)), orth_median=float(np.median(orth)))
    for k, v in V.items(): row[k] = dict(value=float(v[f]), pct_ipa=float((ipa < v[f]).mean()), pct_orth=float((orth < v[f]).mean()), outside=bool(v[f] < lo or v[f] > hi))
    row["outside_all_inventories"] = all(row[f"VMS {t}"]["outside"] for t in ("T0", "T1", "T2", "T3")); B[f] = row
out["B"] = B; out["B_outside_readable"] = [f for f in readable if B[f]["outside_all_inventories"]]
# C. joint
X = np.array([[x["orth"][f] for f in readable] for x in AL]); mu, sd = X.mean(0), X.std(0) + 1e-12; Z = (X - mu) / sd
Dm = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(Dm, np.inf); loo = Dm.min(1); thr = float(np.percentile(loo, 95))
C = dict(threshold95=thr, loo_median=float(np.median(loo)))
for k, v in V.items():
    z = (np.array([v[f] for f in readable]) - mu) / sd; d = np.sqrt(((Z - z) ** 2).sum(1)); j = int(d.argmin())
    C[k] = dict(nearest=AL[j]["name"], dist=float(d[j]), inside=bool(d[j] < thr), worst_features=sorted(zip(readable, np.abs(z).round(2).tolist()), key=lambda t: -t[1])[:3])
out["C"] = C
# D. generalisation gates
fam = np.array([x["family"] for x in AL]); y = np.array([x["ipa"]["c3"] for x in AL]); pred = np.zeros(len(AL))
for g in set(fam):
    tr = fam != g; Zt = Z[tr]; A_ = np.hstack([Zt, np.ones((tr.sum(), 1))]); w = np.linalg.solve(A_.T @ A_ + 1.0 * np.eye(A_.shape[1]), A_.T @ y[tr])
    pred[~tr] = np.hstack([Z[~tr], np.ones(((~tr).sum(), 1))]) @ w
r2 = float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
cnt = collections.Counter(fam); keep = np.array([cnt[f] >= 3 for f in fam]); Zk, fk = Z[keep], fam[keep]
Dk = np.sqrt(((Zk[:, None] - Zk[None]) ** 2).sum(-1)); np.fill_diagonal(Dk, np.inf); hit = []
for i in range(len(Zk)):
    nn = np.argsort(Dk[i])[:3]; hit.append(collections.Counter(fk[nn]).most_common(1)[0][0] == fk[i])
acc = float(np.mean(hit)); base = max(collections.Counter(fk).values()) / len(fk)
out["D"] = dict(c3_R2_lofo=r2, c3_gate=bool(r2 >= 0.5), family_acc=acc, family_baseline=float(base), family_gate=bool(acc >= base + 0.2), families=dict(collections.Counter(fk)))
if r2 >= 0.5:
    A_ = np.hstack([Z, np.ones((len(Z), 1))]); w = np.linalg.solve(A_.T @ A_ + np.eye(A_.shape[1]), A_.T @ y)
    out["D"]["c3_pred"] = {k: float(np.append((np.array([v[f] for f in readable]) - mu) / sd, 1) @ w) for k, v in V.items()}
if acc >= base + 0.2:
    out["D"]["family_pred"] = {}
    for k, v in V.items():
        z = (np.array([v[f] for f in readable]) - mu) / sd; nn = np.argsort(np.sqrt(((Zk - z) ** 2).sum(1)))[:3]; out["D"]["family_pred"][k] = list(fk[nn])
json.dump(out, open(D / "out_phonotactics.json", "w"), indent=1)
print("readable", {f: round(rd[f], 2) for f in F}); print("-> readable:", readable)
for f in F:
    b = B[f]; print(f"{f:7s} ipa {b['ipa_range'][0]:.3f}-{b['ipa_range'][1]:.3f} orth {b['orth_range'][0]:.3f}-{b['orth_range'][1]:.3f} | " + " ".join(f"{k.replace('VMS ','')}:{b[k]['value']:.3f}{'*' if b[k]['outside'] else ''}" for k in V))
print("outside on readable, all inventories:", out["B_outside_readable"])
print("C thr", round(thr, 2), {k: (c["nearest"], round(c["dist"], 2), c["inside"], c["worst_features"]) for k, c in C.items() if isinstance(c, dict)})
print("D", out["D"])
