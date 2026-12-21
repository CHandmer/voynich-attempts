"""langbank v1 analysis (pre-registered NOTES 2026-12-19): robust-z fingerprint distances, validity gate, VMS readout.
Two distances: WC (W+C, texts with C) and W (all). Tiers: full (N=34863, texts >= 34,863 tokens) and short (N=5000, texts 5,000-34,862).
Natural pool = not constructed, segmented, iso3 known. Secondary (not registered): strict gate excluding same-language same-genre candidates.
-> reports/langbank_rank.json"""
import json, math, pathlib
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; LB = R / "data/langbank"
WK = ["R2", "types", "hapax", "zipf", "top1", "top10", "redup"]; CK = ["h1", "h2", "h3", "h2_over_h1", "wlen", "wlen_sd", "density"]
cat = {e["id"]: e for e in map(json.loads, open(LB / "catalog.jsonl"))}
F = [json.loads(l) for l in open(LB / "features.jsonl")]
def analyse(tier, N):
    rows = [f for f in F if f.get("N") == N and "error" not in f]
    nat = [f for f in rows if f["id"] in cat and not cat[f["id"]]["constructed"] and cat[f["id"]]["iso3"] and cat[f["id"]]["tier"] == tier]
    vms = [f for f in rows if f["id"].startswith("VMS:")]
    out = {}
    for dist in ("WC", "W", "W_clean"):   # W_clean (secondary): W, dropping Wikipedia/Wikisource texts with R2 > 0.8 (template residue)
        keys = WK + (CK if dist == "WC" else [])
        pool = [f for f in nat if dist != "WC" or f["C"]]
        if dist == "W_clean": pool = [f for f in pool if not (cat[f["id"]]["source"] in ("wikipedia", "wikisource") and f["W"]["R2"] > 0.8)]
        X = np.array([[f["W"][k] for k in WK] + ([f["C"][k] for k in CK] if dist == "WC" else []) for f in pool], float)
        med = np.nanmedian(X, 0); mad = np.nanmedian(np.abs(X - med), 0) * 1.4826; mad[mad == 0] = 1
        Z = (X - med) / mad; ids = [f["id"] for f in pool]; meta = [cat[i] for i in ids]
        D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(D, np.inf)
        # validity gate
        bylang = defaultdict(list)
        for k, m in enumerate(meta): bylang[m["iso3"]].append(k)
        elig = [k for k, m in enumerate(meta) if len({(meta[j]["layer"], meta[j]["genre"]) for j in bylang[m["iso3"]]}) >= 2]
        def gate(strict):
            sl = sf = sg = 0; chance = []
            for k in elig:
                m = meta[k]; d = D[k].copy()
                if strict: d[[j for j in bylang[m["iso3"]] if meta[j]["genre"] == m["genre"]]] = np.inf
                j = int(np.argmin(d)); n = meta[j]
                same_l = n["iso3"] == m["iso3"]; same_f = m["family"] not in ("?", "") and n["family"] == m["family"]
                sl += same_l; sf += (same_l or same_f); sg += (n["genre"] == m["genre"] and n["family"] != m["family"])
                cand = [i for i in range(len(meta)) if np.isfinite(d[i])]
                chance.append(sum(meta[i]["iso3"] == m["iso3"] for i in cand) / max(1, len(cand)))
            n = max(1, len(elig)); ch = float(np.mean(chance)) if chance else 0
            r = dict(n=len(elig), same_language=sl / n, same_language_or_family=sf / n, same_genre_other_family=sg / n, chance_same_language=ch,
                     a=sf / n > sg / n, b=(sl / n) >= 3 * ch)
            r["pass"] = bool(r["a"] and r["b"]); return r
        g = gate(False); gs = gate(True)
        nn = D.min(1); iso_ = np.array([m["iso3"] for m in meta]); nn_dl = np.array([D[k][iso_ != iso_[k]].min() for k in range(len(meta))])
        res = dict(n_pool=len(pool), gate=g, gate_strict_secondary=gs, vms={})
        for v in vms:
            if dist == "WC" and not v["C"]: continue
            x = np.array([v["W"][k] for k in WK] + ([v["C"][k] for k in CK] if dist == "WC" else []), float); z = (x - med) / mad
            d = np.sqrt(((Z - z) ** 2).sum(1)); o = np.argsort(d)
            res["vms"][v["id"]] = dict(nearest=[dict(id=ids[i], name=meta[i]["name"], iso3=meta[i]["iso3"], family=meta[i]["family"], genre=meta[i]["genre"],
                                                     period=meta[i]["period"], d=round(float(d[i]), 3)) for i in o[:20]],
                                       nn_distance=float(d[o[0]]), nn_percentile=float((nn < d[o[0]]).mean() * 100), nn_percentile_vs_difflang=float((nn_dl < d[o[0]]).mean() * 100),
                                       z={k: round(float(a), 2) for k, a in zip(keys, z)},
                                       family_top20=Counter(meta[i]["family"] for i in o[:20]).most_common(6),
                                       genre_top20=Counter(meta[i]["genre"] for i in o[:20]).most_common(6),
                                       extra=[dict(id=ids[i], name=meta[i]["name"], iso3=meta[i]["iso3"], genre=meta[i]["genre"], d=round(float(d[i]), 3), rank=int(r) + 1)
                                              for r, i in enumerate(o) if ids[i].startswith("extra:")])   # v1.1 readout (c)
        out[dist] = res
    return out
res = {"full": analyse("full", 34863), "short": analyse("short", 5000)}
import sys
json.dump(res, open(R / (sys.argv[1] if len(sys.argv) > 1 else "reports/langbank_rank.json"), "w"), indent=1, ensure_ascii=False)
for t, r in res.items():
    for dist, x in r.items():
        print(f"== {t} {dist} pool {x['n_pool']} gate {x['gate']}\n   strict {x['gate_strict_secondary']}")
        for v, y in x["vms"].items():
            print(" ", v, "NN pct", round(y["nn_percentile"], 1), "vs diff-lang", round(y["nn_percentile_vs_difflang"], 1), "| top:", [(n["name"], n["genre"], n["d"]) for n in y["nearest"][:8]])
            print("   z", y["z"]); print("   fam", y["family_top20"], "genre", y["genre_top20"])
