"""Pre-registered (NOTES 2026-11-23, P5): homophonic solve with a key that depends on position in the line (L3 first/middle/last; P2, P3 word index mod k).
Same solver, nulls, gate and lead rule as homophonic_attack.py. -> data/out_homophonic_position.json"""
import sys, json, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import homophonic_attack as H
SCHEMES = ("L3", "P2", "P3"); NCL = dict(L3=3, P2=2, P3=3)
def classes():
    from genre_wordorder import OWN
    keys = sorted(OWN); test = set(keys[::5]); out = {}
    for sc in SCHEMES:
        def cl(i, n): return (0 if i == 0 else 2 if i == n - 1 else 1) if sc == "L3" else i % NCL[sc]
        tags = {k: [cl(i, len(l)) for l in OWN[k] for i in range(len(l))] for k in keys}
        out[sc] = (np.array([t for k in keys if k not in test for t in tags[k]], np.int32), np.array([t for k in keys if k in test for t in tags[k]], np.int32))
    return out
def plant_pos(x, M, ctr, cte, ncl, seed):
    N = len(ctr) + len(cte); a, b, xa, xb = H.plant(x, M, N, seed); rng = np.random.default_rng(seed + 1)
    s_all = np.concatenate([a, b]); x_all = np.concatenate([xa, xb]); n = len(ctr)       # re-split at the VMS train/test boundary
    ptr, pte, xtr, xte = s_all[:n], s_all[n:], x_all[:n], x_all[n:]
    perms = [rng.permutation(M) for _ in range(ncl)]
    tag = lambda s, c: np.array([perms[cc][ss] + M * cc for ss, cc in zip(s, c)], np.int32)
    return tag(ptr, ctr), tag(pte, cte), xtr, xte
if __name__ == "__main__":
    H.init(); T, herbal = H.lang_texts(); HL = H.letters(herbal); ST = H.vms_streams(); CL = classes(); jobs = []
    for S in ("S1", "S2", "S3"):
        tr, te, M = ST[S]
        for sc in SCHEMES:
            ctr, cte = CL[sc]; assert len(ctr) == len(tr) and len(cte) == len(te), (S, sc, len(ctr), len(tr))
            k = NCL[sc]; Mp = M * k; ttr = (tr + M * ctr).astype(np.int32); tte = (te + M * cte).astype(np.int32); N = len(tr) + len(te)
            ptr, pte, xtr, xte = plant_pos(np.tile(HL, 1 + N // len(HL)), M, ctr, cte, k, 7)
            jobs.append((f"planted|{sc}", S, "Latin", ptr, pte, Mp, 1, xte))
            for lang in H.LM:
                jobs.append((f"vms|{sc}", S, lang, ttr, tte, Mp, 1, None)); rng = np.random.default_rng(3)
                for s in range(2): jobs.append((f"shuffle|{sc}", S, lang, rng.permutation(ttr), rng.permutation(tte), Mp, 2 + s, None))
                for s in range(2): mtr, mte = H.markov(ttr, tte, Mp, 50 + s); jobs.append((f"markov|{sc}", S, lang, mtr, mte, Mp, 4 + s, None))
    print("jobs", len(jobs), flush=True)
    with ProcessPoolExecutor(8, initializer=H.init) as ex: res = list(ex.map(H.job, jobs))
    OUT = {"runs": res, "valid": {}, "lead": []}
    for S in ("S1", "S2", "S3"):
        for sc in SCHEMES:
            P = [r for r in res if r["stream"] == S and r["tag"].endswith("|" + sc)]; pl = next(r for r in P if r["tag"].startswith("planted"))
            nulls = [r for r in P if r["tag"].split("|")[0] in ("shuffle", "markov")]; nl_lat = [r["H"] for r in nulls if r["lang"] == "Latin"]
            valid = pl["acc"] >= 0.8 and pl["H"] < min(nl_lat); OUT["valid"][f"{S}|{sc}"] = valid; cen = []
            for lang in H.LM: nh = [r["H"] for r in nulls if r["lang"] == lang]; cen += [h - np.mean(nh) for h in nh]
            sd = float(np.std(cen)) or 1e-9
            print(f"\n== {S} {sc} (M' {pl['M']}) planted acc {pl['acc']:.2f} H {pl['H']:.3f} vs Latin nulls min {min(nl_lat):.3f} -> {'VALID' if valid else 'VOID'}; null SD {sd:.3f}  | {pl['sample'][:60]}", flush=True)
            for lang in H.LM:
                v = next(r for r in P if r["tag"].startswith("vms") and r["lang"] == lang); nh = [r["H"] for r in nulls if r["lang"] == lang]; nc = [r["coverage"] for r in nulls if r["lang"] == lang]
                z = (np.mean(nh) - v["H"]) / sd; lead = valid and v["H"] < min(nh) and z >= 4 and v["coverage"] > max(nc)
                if lead: OUT["lead"].append((S, sc, lang))
                print(f"   {lang:10s} VMS H {v['H']:.3f} cov {v['coverage']:.3f} | nulls {min(nh):.3f}-{max(nh):.3f} cov max {max(nc):.3f} | z {z:+.1f}{'  LEAD' if lead else ''} | {v['sample'][:50]}", flush=True)
    print("\nleads:", OUT["lead"]); json.dump(OUT, open(D / "out_homophonic_position.json", "w"), indent=1, default=float)
