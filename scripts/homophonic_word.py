"""Pre-registered (NOTES 2026-11-23): whole-word homophonic stream (verbose cipher, one plaintext letter per VMS word). -> data/out_homophonic_word.json"""
import sys, json, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import homophonic_attack as H
H.ITERS["W400"] = H.ITERS["W800"] = 3_000_000
def streams():
    from genre_wordorder import OWN
    keys = sorted(OWN); test = set(keys[::5]); c = collections.Counter(w for k in keys for l in OWN[k] for w in l); out = {}
    for M in (400, 800):
        code = {w: i for i, (w, _) in enumerate(c.most_common(M - 1))}; enc = lambda k: [code.get(w, M - 1) for l in OWN[k] for w in l]
        tr = np.array([x for k in keys if k not in test for x in enc(k)], np.int32); te = np.array([x for k in keys if k in test for x in enc(k)], np.int32)
        out[f"W{M}"] = (tr, te, M, float(np.mean(np.concatenate([tr, te]) == M - 1)))
    return out
def job(a):
    r = H.job(a[:8])
    if a[0] == "planted":                    # accuracy on non-"other" test tokens
        te, M = a[4], a[5]; r["acc_all"] = r["acc"]
        mp = None
    return r
if __name__ == "__main__":
    H.init(); T, herbal = H.lang_texts(); HL = H.letters(herbal); ST = streams(); jobs = []; meta = {}
    for S, (tr, te, M, oth) in ST.items():
        N = len(tr) + len(te); ptr, pte, xtr, xte = H.plant(np.tile(HL, 1 + N // len(HL)), M - 1, N, 7); rng = np.random.default_rng(11)
        ptr = np.where(rng.random(len(ptr)) < oth, M - 1, ptr).astype(np.int32); keep = rng.random(len(pte)) >= oth
        pte = np.where(keep, pte, M - 1).astype(np.int32); xte_eval = np.where(keep, xte, -1)        # -1 never matches: scored only on kept tokens
        meta[S] = dict(M=M, other_share=oth, n_keep=int(keep.sum()), n_test=len(pte))
        jobs.append(("planted", S, "Latin", ptr, pte, M, 1, xte_eval))
        for lang in H.LM:
            jobs.append(("vms", S, lang, tr, te, M, 1, None)); r2 = np.random.default_rng(3)
            for s in range(2): jobs.append(("shuffle", S, lang, r2.permutation(tr), r2.permutation(te), M, 2 + s, None))
            for s in range(2): mtr, mte = H.markov(tr, te, M, 50 + s); jobs.append(("markov", S, lang, mtr, mte, M, 4 + s, None))
    print("streams", meta, "jobs", len(jobs), flush=True)
    with ProcessPoolExecutor(8, initializer=H.init) as ex: res = list(ex.map(H.job, jobs))
    OUT = {"meta": meta, "runs": res, "valid": {}, "lead": []}
    for S in ST:
        P = [r for r in res if r["stream"] == S]; pl = next(r for r in P if r["tag"] == "planted")
        pl["acc_kept"] = pl["acc"] * meta[S]["n_test"] / meta[S]["n_keep"]     # acc was averaged over all test tokens; dropped ones never match
        nulls = [r for r in P if r["tag"] in ("shuffle", "markov")]; nl_lat = [r["H"] for r in nulls if r["lang"] == "Latin"]
        valid = pl["acc_kept"] >= 0.8 and pl["H"] < min(nl_lat); OUT["valid"][S] = valid; cen = []
        for lang in H.LM: nh = [r["H"] for r in nulls if r["lang"] == lang]; cen += [h - np.mean(nh) for h in nh]
        sd = float(np.std(cen)) or 1e-9
        print(f"\n== {S} (M {pl['M']}, other share {meta[S]['other_share']:.2f}) planted acc(kept) {pl['acc_kept']:.2f} H {pl['H']:.3f} vs Latin nulls min {min(nl_lat):.3f} -> {'VALID' if valid else 'VOID'}; null SD {sd:.3f} | {pl['sample'][:60]}", flush=True)
        for lang in H.LM:
            v = next(r for r in P if r["tag"] == "vms" and r["lang"] == lang); nh = [r["H"] for r in nulls if r["lang"] == lang]; nc = [r["coverage"] for r in nulls if r["lang"] == lang]
            z = (np.mean(nh) - v["H"]) / sd; lead = valid and v["H"] < min(nh) and z >= 4 and v["coverage"] > max(nc)
            if lead: OUT["lead"].append((S, lang))
            print(f"   {lang:10s} VMS H {v['H']:.3f} cov {v['coverage']:.3f} | nulls {min(nh):.3f}-{max(nh):.3f} cov max {max(nc):.3f} | z {z:+.1f}{'  LEAD' if lead else ''} | {v['sample'][:50]}", flush=True)
    print("\nleads:", OUT["lead"]); json.dump(OUT, open(D / "out_homophonic_word.json", "w"), indent=1, default=float)
