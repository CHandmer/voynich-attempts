"""Pre-registered (NOTES.md): is the S9 residual page-type heterogeneity? Own-OCR page types by 2-means on word-ending profiles;
pooled vs per-type calibrated M3; S9adj with global and within-page nulls. -> data/out_minimal_order_types.json"""
import sys, json, pathlib, random, zlib
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.battery import _mi
import minimal_order_checks as MC
OWN = MC.OWN

def page_types(P, seed=0):
    ends = Counter(w[-2:] for v in P.values() for l in v for w in l); top = [e for e, _ in ends.most_common(40)]
    keys = list(P); X = []
    for k in keys:
        c = Counter(w[-2:] for l in P[k] for w in l); n = max(1, sum(c.values())); X.append([c[e] / n for e in top])
    X = np.array(X); n = np.array([sum(len(l) for l in P[k]) for k in keys]); big = n >= 30
    mu, sd = X[big].mean(0), X[big].std(0) + 1e-9; Z = (X - mu) / sd
    rng = np.random.default_rng(seed); best = None
    for _ in range(20):
        c = Z[big][rng.choice(big.sum(), 2, replace=False)]
        for _ in range(100):
            lab = ((Z[big][:, None] - c[None]) ** 2).sum(-1).argmin(1)
            if len(set(lab)) < 2: break
            nc = np.array([Z[big][lab == j].mean(0) for j in range(2)])
            if np.allclose(nc, c): break
            c = nc
        if len(set(lab)) < 2: continue
        inert = sum(((Z[big][lab == j] - c[j]) ** 2).sum() for j in range(2))
        if best is None or inert < best[0]: best = (inert, c)
    lab = ((Z[:, None] - best[1][None]) ** 2).sum(-1).argmin(1)
    edy = lambda j: np.mean([w.endswith("edy") for k, t in zip(keys, lab) if t == j for l in P[k] for w in l])
    if edy(0) > edy(1): lab = 1 - lab           # name type 1 the high-edy ("B-like") cluster
    return {k: int(t) for k, t in zip(keys, lab)}, {"edy_rate": [edy(0), edy(1)] if edy(0) <= edy(1) else [edy(1), edy(0)]}

def s9adj2(P, seed=0, within_page=True):
    prs = [(k, a, b) for k, v in P.items() for l in v for a, b in zip(l, l[1:]) if len(a) > 2 and len(b) > 2]
    top = {w for w, _ in Counter([a for _, a, _ in prs] + [b for _, _, b in prs]).most_common(50)}; f = lambda w: w if w in top else "UNK"
    real = _mi([(f(a), f(b)) for _, a, b in prs]); rng = random.Random(seed); sh = []
    for _ in range(5):
        if within_page:
            by = {}
            for i, (k, _, b) in enumerate(prs): by.setdefault(k, []).append(i)
            rs = [None] * len(prs)
            for idx in by.values():
                vals = [prs[i][2] for i in idx]; rng.shuffle(vals)
                for i, v in zip(idx, vals): rs[i] = v
        else:
            rs = [b for _, _, b in prs]; rng.shuffle(rs)
        sh.append(_mi([(f(a), f(b)) for (_, a, _), b in zip(prs, rs)]))
    return real - float(np.mean(sh))

def meas(P): return {"S9adj": s9adj2(P, within_page=False), "S9adj_page": s9adj2(P)}

if __name__ == "__main__":
    T, info = page_types(OWN); info["n_pages"] = [sum(1 for t in T.values() if t == j) for j in range(2)]
    print("types", info, flush=True); res = {"types": info, "folds": {}}
    for fold in range(3):
        HELD = {k: v for k, v in OWN.items() if zlib.crc32(k.encode()) % 3 == fold}; TRAIN = {k: v for k, v in OWN.items() if k not in HELD}
        r = {"VMS": meas(HELD)}
        for j in range(2): r[f"VMS type{j}"] = meas({k: v for k, v in HELD.items() if T[k] == j})
        for n in (1, 2):
            kE, kS = MC.keyfns(TRAIN, n); C, Fs, Fe = MC.calibrate(TRAIN, kE, kS)
            r[f"pooled {n}g"] = {m: float(np.mean([meas(MC.gen(HELD, C, kE, kS, Fs, Fe, s))[m] for s in range(6)])) for m in ("S9adj", "S9adj_page")}
            par = {}
            for j in range(2):
                TR = {k: v for k, v in TRAIN.items() if T[k] == j}; kEj, kSj = MC.keyfns(TR, n); par[j] = (kEj, kSj) + MC.calibrate(TR, kEj, kSj)
            ms = []
            for s in range(6):
                G = {}
                for j in range(2):
                    kEj, kSj, Cj, Fsj, Fej = par[j]; G.update(MC.gen({k: v for k, v in HELD.items() if T[k] == j}, Cj, kEj, kSj, Fsj, Fej, s))
                ms.append(meas(G))
            r[f"per-type {n}g"] = {m: float(np.mean([x[m] for x in ms])) for m in ("S9adj", "S9adj_page")}
        res["folds"][fold] = r; print(f"--- fold {fold}", flush=True)
        for k, v in r.items(): print(f"  {k:16s} S9adj {v['S9adj']:.4f}  S9adj_page {v['S9adj_page']:.4f}", flush=True)
    for nm in ("pooled 2g", "per-type 2g", "pooled 1g", "per-type 1g"):
        rr = [(f["VMS"]["S9adj_page"] - f[nm]["S9adj_page"]) / f["VMS"]["S9adj_page"] for f in res["folds"].values()]
        res[f"r_{nm}"] = rr; print(f"residual fraction {nm}: {np.round(rr, 2)} mean {np.mean(rr):.2f}")
    json.dump(res, open(D / "out_minimal_order_types.json", "w"), indent=1)
