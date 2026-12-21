"""Registered 2026-12-13 (NOTES, "basin map"). Decision quality of filler-RAW as a function of how correct the context is: for sampled
types, every window word is scored on the held blocks containing the type, with a fraction c of the OTHER top-100 types set to the truth
and the rest at rank-match. -> reports/basin_test.json"""
import sys, json, random, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK, filler_search as FS
C.MODE = "filler"; R = MD.R; OUT = R / "reports/basin_test.json"; NT = 15; LO, HI = 15, 20; CS = (0.25, 0.5, 0.75)
def ci(x, B=2000):
    x = np.asarray(x, float); i = np.random.default_rng(0).integers(0, len(x), (B, len(x))); return [round(float(np.percentile(x[i].mean(1), q)), 3) for q in (2.5, 97.5)]
if __name__ == "__main__":
    S = NE.Scorer(); res = {}; prev = json.load(open(R / "reports/decision_test.json"))
    for spec, ls in SK.PLANTS:
        P0, truth = MD.plant(spec, "one-to-one", 5); P = SK.shuffle(P0, 0.75); fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
        types = [t for t, _ in fc.most_common()][:100]; HB = FS.blocks(held); lm = MD.LM(MD.lm_tokens(ls)); rk = {t: lm.words[i] for i, t in enumerate(types)}
        win = {t: lm.words[max(0, 5 * (i // 5) - LO):5 * (i // 5) + HI] for i, t in enumerate(types)}
        elig = [t for t in types if truth[t] in win[t]]; samp = [elig[i] for i in np.linspace(0, len(elig) - 1, min(NT, len(elig))).astype(int)]; rows = []
        for t in samp:
            Bt = [b for b in HB if any(t in l for l in b)]; row = dict(type=t, true=truth[t])
            for c in CS:
                rng = random.Random(hash((spec, t, c)) % 2 ** 31); others = [u for u in types if u != t]; good = set(rng.sample(others, int(round(c * len(others)))))
                K = {u: (truth[u] if u in good else rk[u]) for u in types}; items = []
                for w in win[t]:
                    k2 = dict(K); k2[t] = w
                    for b in Bt: txt, spans, _ = NE.render(b, k2, "filler")[0]; items.append((txt, spans))
                v = np.array(C.batch_lps(S, items)).reshape(len(win[t]), len(Bt)).sum(1); ti = win[t].index(truth[t])
                row[f"c{c}_top1"] = bool(v.argmax() == ti); row[f"c{c}_rankfrac"] = float((v > v[ti]).sum() / (len(v) - 1))
            rows.append(row); print(spec, t, truth[t], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items() if k.startswith("c")}, flush=True)
        pr = {r["type"]: r for r in prev[spec]["rows"]}; summ = {}
        for c, key in (("start", "START"), *((str(c), None) for c in CS), ("true", "TRUE")):
            if key: rf = [pr[r["type"]][f"{key}_raw_rankfrac"] for r in rows]; t1 = [pr[r["type"]][f"{key}_raw_top1"] for r in rows]
            else: rf = [r[f"c{c}_rankfrac"] for r in rows]; t1 = [r[f"c{c}_top1"] for r in rows]
            summ[c] = dict(rankfrac=round(float(np.mean(rf)), 3), rankfrac_ci=ci(rf), top1=round(float(np.mean(t1)), 3), top1_ci=ci(t1), top_third=round(float(np.mean([x <= 1 / 3 for x in rf])), 3))
        res[spec] = dict(summary=summ, rows=rows); print("SUMMARY", spec, summ, flush=True); json.dump(res, open(OUT, "w"), indent=1)
