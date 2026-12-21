"""Pre-registered (NOTES 2026-11-22): v2 of the families-only topic test: tail statistic, parametric-bootstrap calibration, planted power.
-> data/out_family_null_topics_v2.json"""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import family_null_topics as F1, colocality as CO, robust_checks as RC, multilang_stats as M, genre_wordorder as GW
NNULL, NREF, NPOW = 40, 30, 10
def pair_assoc(C, sizes, idx, Dsub):
    X = C[:, idx].T / sizes[None, :]; X = X - X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12; A = X @ X.T
    iu = np.triu_indices(len(idx), 1); return A[iu], Dsub[iu]
def fit_beta(C, corp, idx, Dsub, rng):
    a, d = pair_assoc(C, corp.sizes, idx, Dsub); r1 = a[d == 1].mean(); best = None
    for b in F1.BETAS:
        q = F1.null_q(C, corp, b); e1 = np.mean([pair_assoc(F1.draw(q, corp.sizes, rng), corp.sizes, idx, Dsub)[0][d == 1].mean() for _ in range(6)])
        if best is None or abs(e1 - r1) < best[0]: best = (abs(e1 - r1), b, q)
    return best[1], best[2]
def T_stat(C, corp, idx, Dsub, rng):
    b, q = fit_beta(C, corp, idx, Dsub, rng); a, d = pair_assoc(C, corp.sizes, idx, Dsub); m = d >= 3
    pooled = np.concatenate([pair_assoc(F1.draw(q, corp.sizes, rng), corp.sizes, idx, Dsub)[0][m] for _ in range(NNULL)])
    thr = np.percentile(pooled, 99); return float((a[m] > thr).mean() / 0.01 - 1), b
def run(corp, name, rng, power=True):
    out = {}
    for band in ("F", "R"):
        idx = F1.band_idx(corp.f, band); Dsub = F1.bdist(corp, idx)
        Td, b = T_stat(corp.C, corp, idx, Dsub, rng); q = F1.null_q(corp.C, corp, b)
        ref = [T_stat(F1.draw(q, corp.sizes, rng), corp, idx, Dsub, rng)[0] for _ in range(NREF)]
        p = float(np.mean([x < Td for x in ref]) + 0.5 * np.mean([x == Td for x in ref])); hi = float(np.percentile(ref, 97.5)); res = dict(types=len(idx), beta=b, T=Td, ref=ref, p=p, ref975=hi)
        if power:
            pw = {}
            for g in (1.5, 2, 3):
                pw[g] = float(np.mean([T_stat(F1.plant(q, corp, band, g, rng), corp, idx, Dsub, rng)[0] > hi for _ in range(NPOW)]))
            res["power"] = pw; res["valid"] = pw[2] >= 0.8
        out[band] = res
        print(f"{name:24s} band {band}: types {len(idx):4d} beta {b:<4} T {Td:+.3f} ref mean {np.mean(ref):+.3f} 97.5% {hi:+.3f} p {p:.3f}" + (f" power {res['power']} valid {res['valid']}" if power else ""), flush=True)
    return out
if __name__ == "__main__":
    rng = np.random.default_rng(1); DL = RC.dialects(); OUT = {}
    for d in ("A", "B"):
        pages = [[w for l in DL[d][k] for w in l] for k in sorted(DL[d])]; OUT[f"VMS {d}"] = run(F1.Corpus(CO.enc_pages(pages)), f"VMS own {d}-like", rng)
    C = M.corpora(35000)
    for k in ("Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "English (KJV)"):
        w = [x for x in C[k] if x][:35000]; pages, i = [], 0
        for n in [sum(len(l) for l in v) for v in GW.OWN.values()]:
            if i >= len(w): break
            pages.append(w[i:i + n]); i += n
        OUT[k[:30]] = run(F1.Corpus(pages), k[:24], rng, power=False)
    for band in ("F", "R"):
        v = [OUT[f"VMS {d}"][band] for d in ("A", "B")]
        verdict = "not powered" if not all(x["valid"] for x in v) else "beyond families" if all(x["p"] > 0.975 for x in v) else "not detected beyond families"
        print(f"VERDICT band {band}: {verdict} (p A {v[0]['p']:.3f}, B {v[1]['p']:.3f}; power at 2: {v[0]['power'][2]}, {v[1]['power'][2]})"); OUT[f"verdict_{band}"] = verdict
    json.dump(OUT, open(D / "out_family_null_topics_v2.json", "w"), indent=1, default=float)
