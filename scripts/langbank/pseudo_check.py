"""Pseudo-text controls scoring (pre-registered NOTES 2026-12-20): D1 leave-one-mechanism-out 1-NN discrimination; D2 VMS label if D1 passes;
tuned mechanisms' distance to VMS-ZL; constructed languages. -> reports/langbank_pseudo.json"""
import sys, json, glob, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; sys.path[:0] = [str(R / "scripts"), str(R), str(R / "scripts/langbank")]
import importlib.util as u
s = u.spec_from_file_location("F", R / "scripts/langbank/features.py"); F = u.module_from_spec(s); s.loader.exec_module(F)
from tok import words
N = 34863; WK = ["R2", "types", "hapax", "zipf", "top1", "top10", "redup"]; CK = ["h1", "h2", "h3", "h2_over_h1", "wlen", "wlen_sd", "density"]
cat = {e["id"]: e for e in map(json.loads, open(LB / "catalog.jsonl"))}; FF = [json.loads(l) for l in open(LB / "features.jsonl")]
full = [f for f in FF if f.get("N") == N and f["id"] in cat and cat[f["id"]]["iso3"] and cat[f["id"]]["tier"] == "full" and f["C"]]
rows = [f for f in full if not cat[f["id"]]["constructed"]]; con = [f for f in full if cat[f["id"]]["constructed"]]
vec = lambda W, C: np.array([W[k] for k in WK] + [C[k] for k in CK], float)
X = np.array([vec(f["W"], f["C"]) for f in rows]); med = np.median(X, 0); mad = np.median(abs(X - med), 0) * 1.4826; mad[mad == 0] = 1
Z = (X - med) / mad; n = len(Z); D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf); p95 = float(np.percentile(D.min(1), 95))
def score(path):
    ws = words(open(path, encoding="utf-8").read()); W, C = F.feats(ws[:N]); return (vec(W, C) - med) / mad, len(ws), W, C
P = {pathlib.Path(p).stem: score(p) for p in sorted(glob.glob(str(LB / "synthetic/pseudo/untuned/*.txt")))}
T = {pathlib.Path(p).stem: score(p) for p in sorted(glob.glob(str(LB / "synthetic/pseudo/tuned/*.txt")))}
names = list(P); mech = [k.split("_")[0] for k in names]; PZ = np.array([P[k][0] for k in names])
dist = lambda A, b: np.sqrt(((A - b) ** 2).sum(-1))
out = dict(pool=n, p95=p95, untuned={}, tuned={}, constructed={})
pseudo_hits = 0
for i, k in enumerate(names):
    others = [j for j in range(len(names)) if mech[j] != mech[i]]
    dn = dist(Z, PZ[i]).min(); dp = dist(PZ[others], PZ[i]).min(); hit = bool(dp < dn); pseudo_hits += hit
    out["untuned"][k] = dict(tokens=P[k][1], d_nat=round(float(dn), 2), d_pseudo_other_mech=round(float(dp), 2), called_pseudo=hit, outlier=bool(dn > p95),
                             nn_natural=rows[int(np.argmin(dist(Z, PZ[i])))]["id"])
nat_fp = 0
for i in range(n):
    dn = D[i].min(); dp = dist(PZ, Z[i]).min(); nat_fp += dp < dn
rp = pseudo_hits / len(names); rn = 1 - nat_fp / n; bal = (rp + rn) / 2
out["D1"] = dict(pseudo_recall=rp, natural_recall=rn, natural_called_pseudo=int(nat_fp), balanced_accuracy=bal, pass_=bool(bal >= 0.80 and rp >= 0.60))
VZ = {}
for f in FF:
    if f["id"].startswith("VMS:") and f.get("N") == N: VZ[f["id"]] = (vec(f["W"], f["C"]) - med) / mad
for v, z in VZ.items():
    dn = dist(Z, z); dp = dist(PZ, z)
    out[v] = dict(d_nat=round(float(dn.min()), 2), nn_nat=rows[int(dn.argmin())]["id"], d_pseudo=round(float(dp.min()), 2), nn_pseudo=names[int(dp.argmin())],
                  D2_label=("pseudo" if dp.min() < dn.min() else "natural") if out["D1"]["pass_"] else "not assigned (D1 failed)")
for k, (z, nt, W, C) in T.items():
    d = float(dist(VZ["VMS:zl"], z)); out["tuned"][k] = dict(tokens=nt, d_vms_zl=round(d, 2), reproduces=bool(d <= p95), d_nat=round(float(dist(Z, z).min()), 2),
                                                           z_minus_vms={a: round(float(b), 2) for a, b in zip(WK + CK, z - VZ["VMS:zl"])})
for f in con:
    z = (vec(f["W"], f["C"]) - med) / mad; dn = float(dist(Z, z).min()); out["constructed"][f["id"]] = dict(d_nat=round(dn, 2), outlier=bool(dn > p95))
json.dump(out, open(R / "reports/langbank_pseudo.json", "w"), indent=1, default=float)
print("D1", out["D1"]); print("p95", round(p95, 2))
for k, v in out["untuned"].items(): print(f"  {k:22s} d_nat {v['d_nat']:5.2f} d_pseudo {v['d_pseudo_other_mech']:5.2f} pseudo {v['called_pseudo']} outlier {v['outlier']} {v['nn_natural']}")
for v in VZ: print(v, out[v])
for k, v in out["tuned"].items(): print("tuned", k, v["tokens"], "d_vms", v["d_vms_zl"], "reproduces", v["reproduces"], "d_nat", v["d_nat"])
print("constructed outliers", sum(v["outlier"] for v in out["constructed"].values()), "of", len(out["constructed"]))
