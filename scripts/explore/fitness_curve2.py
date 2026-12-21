"""Registered 2026-12-12 (NOTES, "fitness curve v2"). Frequency-neutral whole-sparse-key fitness (LL in context minus no-context LL per
decoded token) vs fraction of true bands; Dstream null; attractor keys (rank-match, bigram-search). -> reports/fitness_curve_v2.json"""
import os, sys, json, random, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK, fitness_curve as FC
R = MD.R; MODE = "bracket"
def blocks(lines): return [lines[i:i + NE.BLOCK] for i in range(0, len(lines) - NE.BLOCK + 1, NE.BLOCK)]
def score(S, BL, key, nc):
    items = []; ncs = []; nw = []
    for b in BL:
        txt, spans, words = NE.render(b, key, MODE)[0]; items.append((txt, spans)); nw.append(len(words))
        for w in set(words):
            if w not in nc: nc[w] = S.nocontext(w)
        ncs.append(sum(nc[w] for w in words))
    lp = np.array(C.batch_lps(S, items)); return lp, lp - np.array(ncs), np.array(nw, float)
def boot_step(d_by_plant, n_by_plant, B=2000):
    g = np.random.default_rng(0); out = []
    for _ in range(B):
        num = den = 0.0
        for d, n in zip(d_by_plant, n_by_plant):
            i = g.integers(0, len(d), len(d)); num += d[i].sum(); den += n[i].sum()
        out.append(num / den)
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]
if __name__ == "__main__":
    S = NE.Scorer(); out = {}; rng = random.Random(3); OUT = R / "reports/fitness_curve_v2.json"; nc = {}; runs = []
    for spec, ls in SK.PLANTS:
        P, truth = MD.plant(spec, "one-to-one", 5); runs.append((spec, ls, SK.shuffle(P, 0.75), truth))
    lmL = MD.LM(MD.lm_tokens("Latin")); P = SK.shuffle(MD.nulls_text("Dstream"), 0.75); fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
    runs.append(("Dstream", "Latin", P, {t: lmL.words[min(i, len(lmL.words) - 1)] for i, (t, _) in enumerate(fc.most_common())}))
    step = {"d": [], "n": []}
    for spec, ls, P, truth in runs:
        fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l); types = [t for t, _ in fc.most_common()][:100]; BL = blocks(fit); HB = blocks(held)
        tw = lambda k: round(sum(fc[t] for t in types if k[t] == truth[t]) / sum(fc[t] for t in types), 3)
        rows = []; base = None; per = collections.defaultdict(list)
        for f, r, k in FC.keys_for(types, truth, rng):
            lp, cor, nw = score(S, BL, k, nc); hl, hc, hn = score(S, HB, k, nc)
            if f == 0.0: base = (lp, cor, nw, hl, hc, hn)
            per[f].append(cor)
            rows.append(dict(f=f, rep=r, tw_share=tw(k), raw=round(float((lp - base[0]).sum() / base[2].sum()), 4), corr=round(float((cor - base[1]).sum() / base[2].sum()), 4),
                             held_corr=round(float((hc - base[4]).sum() / base[5].sum()), 4), corr_blocks=cor.tolist()))
            print(spec, f, r, rows[-1]["tw_share"], rows[-1]["raw"], rows[-1]["corr"], rows[-1]["held_corr"], flush=True)
        res = dict(rows=rows, n_blocks=len(BL), nw=base[2].tolist())
        if spec != "Dstream":
            d = np.mean(per[0.25], 0) - per[0.0][0]; step["d"].append(d); step["n"].append(base[2])
            res["step025"] = dict(mean=round(float(d.sum() / base[2].sum()), 4), ci=boot_step([d], [base[2]]))
            lm = MD.LM(MD.lm_tokens(ls)); rk = {t: lm.words[i] for i, t in enumerate(types)}
            MD.MINC = 10; MD.SWAPS = 20; sol = MD.solve(P, lm, seed=5, truth=truth, keep_keys=True); bk = sol["keys"][sol["best_chain"]]; bk = {t: bk.get(t, rk[t]) for t in types}
            tk = {t: truth[t] for t in types}; att = {}
            for nm, k in (("truth", tk), ("rank_match", rk), ("bigram", bk)):
                lp, cor, nw = score(S, BL, k, nc); att[nm] = dict(raw=round(float(lp.sum() / nw.sum()), 4), corr=round(float(cor.sum() / nw.sum()), 4), tw_share=tw(k))
            res["attractors"] = att; print(spec, "attractors", att, flush=True)
        out[spec] = res; json.dump(out, open(OUT, "w"), indent=1)
    out["pooled_step025"] = dict(mean=round(float(sum(d.sum() for d in step["d"]) / sum(n.sum() for n in step["n"])), 4), ci=boot_step(step["d"], step["n"]))
    json.dump(out, open(OUT, "w"), indent=1); print("POOLED 0.25 STEP", out["pooled_step025"])
