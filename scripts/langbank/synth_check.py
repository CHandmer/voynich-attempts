"""Synthetic-language check (pre-registered NOTES 2026-12-19). Pilot texts in data/langbank/synthetic/pilot/{iso}/part*.txt.
Full tier N=34863, W+C distance, robust z on the real natural pool. P1: same-ISO real text within nearest 1% for >=4/6.
P2: nearest-real distance <= 95th pct of real NN distances for >=5/6. P3: with synthetics in the pool, <3/6 have a synthetic as overall NN.
Usage: synth_check.py [pilot|gap]  -> reports/langbank_synth_{mode}.json"""
import sys, json, glob, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"; sys.path[:0] = [str(R / "scripts"), str(R), str(R / "scripts/langbank")]
import importlib.util as u
s = u.spec_from_file_location("F", R / "scripts/langbank/features.py"); F = u.module_from_spec(s); s.loader.exec_module(F)
from tok import words
N = 34863; WK = ["R2", "types", "hapax", "zipf", "top1", "top10", "redup"]; CK = ["h1", "h2", "h3", "h2_over_h1", "wlen", "wlen_sd", "density"]
mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
cat = {e["id"]: e for e in map(json.loads, open(LB / "catalog.jsonl"))}
rows = [f for f in map(json.loads, open(LB / "features.jsonl")) if f.get("N") == N and f["id"] in cat and not cat[f["id"]]["constructed"]
        and cat[f["id"]]["iso3"] and cat[f["id"]]["tier"] == "full" and f["C"]]
vec = lambda W, C: np.array([W[k] for k in WK] + [C[k] for k in CK], float)
X = np.array([vec(f["W"], f["C"]) for f in rows]); med = np.median(X, 0); mad = np.median(abs(X - med), 0) * 1.4826; mad[mad == 0] = 1
Z = (X - med) / mad; iso = np.array([cat[f["id"]]["iso3"] for f in rows]); n = len(rows); k1 = round(0.01 * n)
D = np.sqrt(((Z[:, None] - Z[None]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf); nn = D.min(1); p95 = float(np.percentile(nn, 95))
syn = {}
for d in sorted(glob.glob(str(LB / f"synthetic/{mode}/*/"))):
    code = pathlib.Path(d).name; t = "\n".join(open(p, encoding="utf-8").read() for p in sorted(glob.glob(str(pathlib.Path(d) / "part*.txt")))); ws = words(t)
    if len(ws) < N: print(code, "short", len(ws)); continue
    W, C = F.feats(ws[:N]); syn[code] = dict(W=W, C=C, tokens=len(ws), z=(vec(W, C) - med) / mad)
out = dict(mode=mode, pool=n, k1=k1, p95_real_nn=p95, texts={})
for code, x in syn.items():
    d = np.sqrt(((Z - x["z"]) ** 2).sum(1)); o = np.argsort(d); same = [i for i in range(n) if iso[i] == code]
    rank_same = int(min(np.where(np.isin(o, same))[0]) + 1) if same else None
    realsame = Z[same]; zdiff = {k: round(float(a), 2) for k, a in zip(WK + CK, x["z"] - np.median(realsame, 0))} if same else None
    out["texts"][code] = dict(tokens=x["tokens"], nn_real=[(rows[i]["id"], round(float(d[i]), 2)) for i in o[:8]], nn_dist=float(d[o[0]]),
                              rank_same_language=rank_same, p1=bool(rank_same is not None and rank_same <= k1), p2=bool(d[o[0]] <= p95),
                              z_minus_real_same=zdiff, W={k: round(v, 4) for k, v in x["W"].items()}, C={k: round(v, 4) for k, v in x["C"].items()})
codes = list(syn); S = np.array([syn[c]["z"] for c in codes])
for a, c in enumerate(codes):   # P3: synthetics in pool
    dr = np.sqrt(((Z - S[a]) ** 2).sum(1)).min(); ds = [np.sqrt(((S[b] - S[a]) ** 2).sum()) for b in range(len(codes)) if b != a]
    out["texts"][c]["p3_nn_is_synthetic"] = bool(ds and min(ds) < dr); out["texts"][c]["nearest_synthetic_d"] = round(float(min(ds)), 2) if ds else None
if mode == "pilot":
    base = []
    for c in codes:
        idx = np.where(iso == c)[0]
        for i in idx:
            if len(idx) < 2: continue
            o = np.argsort(D[i]); base.append(dict(id=rows[i]["id"], rank_same=int(min(np.where(np.isin(o, [j for j in idx if j != i]))[0]) + 1)))
    out["real_baseline_loo"] = dict(texts=base, within_k1=sum(b["rank_same"] <= k1 for b in base), n=len(base))
    T = out["texts"].values(); n1 = sum(t["p1"] for t in T); n2 = sum(t["p2"] for t in T); n3 = sum(t["p3_nn_is_synthetic"] for t in T)
    out["P1"] = dict(count=n1, pass_=n1 >= 4); out["P2"] = dict(count=n2, pass_=n2 >= 5); out["P3"] = dict(synthetic_nn=n3, pass_=n3 < 3)
    out["PASS"] = bool(len(codes) == 6 and out["P1"]["pass_"] and out["P2"]["pass_"] and out["P3"]["pass_"])
else:   # gap readout: VMS distance to each synthetic text
    for v in ("zl", "ocr"):
        V = [f for f in map(json.loads, open(LB / "features.jsonl")) if f["id"] == f"VMS:{v}" and f["N"] == N][0]; zv = (vec(V["W"], V["C"]) - med) / mad
        dv = np.sqrt(((Z - zv) ** 2).sum(1)); out[f"vms_{v}"] = dict(nn_real=float(dv.min()), to_synthetic={c: round(float(np.sqrt(((syn[c]["z"] - zv) ** 2).sum())), 2) for c in codes})
json.dump(out, open(R / f"reports/langbank_synth_{mode}.json", "w"), indent=1, ensure_ascii=False, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "texts"}, default=float)[:1500])
for c, t in out["texts"].items(): print(c, t["tokens"], "rank_same", t["rank_same_language"], "p1", t["p1"], "p2", t["p2"], round(t["nn_dist"], 2), "synNN", t.get("p3_nn_is_synthetic"), t["nn_real"][:3])
if mode == "meta" and "vms" in syn:   # improvised-Voynich meta-control (NOTES 2026-12-19): M1 nearest of natural+VMS is VMS; M2 d(VMS-ZL) <= p95
    x = syn["vms"]["z"]; FV = {f["id"]: f for f in map(json.loads, open(LB / "features.jsonl")) if f["id"].startswith("VMS:") and f["N"] == N}
    zv = {k: (vec(v["W"], v["C"]) - med) / mad for k, v in FV.items()}
    cand = [(float(np.sqrt(((Z[i] - x) ** 2).sum())), rows[i]["id"]) for i in range(n)] + [(float(np.sqrt(((z - x) ** 2).sum())), k) for k, z in zv.items()]
    cand.sort(); dz = float(np.sqrt(((zv["VMS:zl"] - x) ** 2).sum()))
    m = dict(nearest=cand[:10], d_to_vms_zl=dz, vms_zl_nn_natural=float(np.sqrt(((Z - zv["VMS:zl"]) ** 2).sum(1)).min()), p95=p95,
             M1=cand[0][1].startswith("VMS:"), M2=dz <= p95, z_synth_minus_vms={k: round(float(a), 2) for k, a in zip(WK + CK, x - zv["VMS:zl"])},
             raw_synth={**{k: round(v, 4) for k, v in syn["vms"]["W"].items()}, **{k: round(v, 4) for k, v in syn["vms"]["C"].items()}},
             raw_vms={**{k: round(v, 4) for k, v in FV["VMS:zl"]["W"].items()}, **{k: round(v, 4) for k, v in FV["VMS:zl"]["C"].items()}})
    json.dump(m, open(R / "reports/langbank_synth_meta_vms.json", "w"), indent=1, default=float); print(json.dumps(m, default=float, indent=0)[:2500])
