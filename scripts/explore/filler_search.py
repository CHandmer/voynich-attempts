"""Registered 2026-12-12 (NOTES, "filler-rendered permutation search"; Casey). Phase 1: fitness check with unknown words rendered as a
neutral nonce word. Phase 2: simulated-annealing permutation search over a frequency-ordered word pool. -> reports/filler_search.json"""
import os, sys, json, math, random, collections, pathlib, time
os.environ.setdefault("NE_NPERM", "2")
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK, fitness_curve as FC
C.MODE = "filler"; R = MD.R; OUT = R / "reports/filler_search.json"; STEPS = int(os.environ.get("FS_STEPS", 400)); NBS = 24; POOL = 200
def blocks(L): return [L[i:i + NE.BLOCK] for i in range(0, len(L) - NE.BLOCK + 1, NE.BLOCK)]
def raw(S, BL, key):
    items, nw = [], []
    for b in BL:
        txt, spans, words = NE.render(b, key, "filler")[0]; items.append((txt, spans)); nw.append(len(words))
    return np.array(C.batch_lps(S, items)), np.array(nw, float)
def order(S, BL, key):
    r = C.block_scores(S, [(b, key, j) for j, b in enumerate(BL)]); return np.array([x for x, _ in r]), np.array([y for _, y in r], float)
def boot(d, n, B=2000):
    i = np.random.default_rng(0).integers(0, len(d), (B, len(d))); bs = d[i].sum(1) / n[i].sum(1); return [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]
def runs():
    out = []
    for spec, ls in SK.PLANTS:
        P, truth = MD.plant(spec, "one-to-one", 5); out.append((spec, ls, SK.shuffle(P, 0.75), truth))
    lmL = MD.LM(MD.lm_tokens("Latin")); P = SK.shuffle(MD.nulls_text("Dstream"), 0.75); fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
    out.append(("Dstream", "Latin", P, {t: lmL.words[min(i, len(lmL.words) - 1)] for i, (t, _) in enumerate(fc.most_common())}))
    return out
def share(k, types, truth, fc): return round(sum(fc[t] for t in types if k.get(t) == truth.get(t)) / sum(fc[t] for t in types), 4)
if __name__ == "__main__":
    S = NE.Scorer(); res = {"phase1": {}, "phase2": {}}; rng = random.Random(3); RUNS = runs(); ctx = {}
    for spec, ls, P, truth in RUNS:   # ---------- phase 1
        fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l); types = [t for t, _ in fc.most_common()][:100]; BL = blocks(fit)
        lm = MD.LM(MD.lm_tokens(ls)); rk = {t: lm.words[i] for i, t in enumerate(types)}; ctx[spec] = (fit, held, fc, types, lm, rk)
        rows = []; base = {}
        for f, r, k in FC.keys_for(types, truth, rng):
            for nm, fn in (("raw", raw), ("order", order)):
                v, n = fn(S, BL, k)
                if f == 0.0: base[nm] = (v, n)
                rows.append(dict(f=f, rep=r, fit=nm, per_tok=round(float(v.sum() / n.sum()), 4), minus_f0=round(float((v - base[nm][0]).sum() / base[nm][1].sum()), 4), blocks=v.tolist()))
            print("P1", spec, f, r, [(x["fit"], x["minus_f0"]) for x in rows[-2:]], flush=True)
        d = {"rows": rows, "n": base["raw"][1].tolist()}
        for nm in ("raw", "order"):
            b0 = np.array(base[nm][0]); n0 = base[nm][1]; s25 = np.mean([np.array(x["blocks"]) for x in rows if x["f"] == 0.25 and x["fit"] == nm], 0) - b0
            s1 = np.array([x["blocks"] for x in rows if x["f"] == 1.0 and x["fit"] == nm][0]) - b0
            d[nm] = dict(step025=round(float(s25.sum() / n0.sum()), 4), step025_ci=boot(s25, n0), f1_minus_f0=round(float(s1.sum() / n0.sum()), 4), f1_ci=boot(s1, n0),
                         curve={str(f): round(float(np.mean([x["minus_f0"] for x in rows if x["f"] == f and x["fit"] == nm])), 4) for f in FC.FS})
        if spec != "Dstream":
            MD.MINC = 10; MD.SWAPS = 20; sol = MD.solve(P, lm, seed=5, truth=truth, keep_keys=True); bk = sol["keys"][sol["best_chain"]]; bk = {t: bk.get(t, rk[t]) for t in types}
            d["attractors"] = {}
            for an, k in (("truth", {t: truth[t] for t in types}), ("rank_match", rk), ("bigram", bk)):
                d["attractors"][an] = {nm: round(float((lambda v: v[0].sum() / v[1].sum())(fn(S, BL, k))), 4) for nm, fn in (("raw", raw), ("order", order))}
            print("P1", spec, "attractors", d["attractors"], flush=True)
        res["phase1"][spec] = d; json.dump(res, open(OUT, "w"), indent=1)
    win = sum(min(v["attractors"]["rank_match"]["raw"], v["attractors"]["bigram"]["raw"]) < v["attractors"]["truth"]["raw"] for s, v in res["phase1"].items() if "attractors" in v)
    FIT = "raw" if win >= 3 else "order"; res["phase2_fitness"] = FIT; res["raw_truth_wins"] = int(win); print("PHASE 2 FITNESS", FIT, "raw truth wins", win, flush=True)
    fn = raw if FIT == "raw" else order
    for spec, ls, P, truth in RUNS:   # ---------- phase 2
        fit, held, fc, types, lm, rk = ctx[spec]; BL = blocks(fit); BL = [BL[i] for i in np.linspace(0, len(BL) - 1, min(NBS, len(BL))).astype(int)]
        pool = lm.words[:POOL]; ceil = share({t: truth[t] for t in types if truth[t] in set(pool)}, types, truth, fc)
        key = dict(rk); used = set(key.values()); pi = {w: i for i, w in enumerate(pool)}
        def F(k): v, n = fn(S, BL, k); return float(v.sum() / n.sum())
        cur = F(key); best, bestf = dict(key), cur; r2 = random.Random(11); t0 = time.time(); acc = 0
        start_share = share(key, types, truth, fc)
        for step in range(STEPS):
            T = 0.02 + (0.002 - 0.02) * step / max(1, STEPS - 1); k2 = dict(key); i = r2.randrange(100); a = types[i]
            if r2.random() < 0.5:
                j = min(99, max(0, i + r2.choice([d for d in range(-10, 11) if d]))); b = types[j]; k2[a], k2[b] = key[b], key[a]
            else:
                c0 = pi.get(key[a], i); cand = [w for w in pool[max(0, c0 - 15):c0 + 16] if w not in used]
                if not cand: continue
                k2[a] = r2.choice(cand)
            f2 = F(k2)
            if f2 >= cur or r2.random() < math.exp((f2 - cur) / T):
                key, cur = k2, f2; used = set(key.values()); acc += 1
                if cur > bestf: best, bestf = dict(key), cur
            if step % 50 == 0: print("P2", spec, step, round(cur, 4), share(key, types, truth, fc), round(time.time() - t0), flush=True)
        tk = {t: truth[t] for t in types}; tf = F(tk)
        hc = collections.Counter(w for l in held for w in l)
        res["phase2"][spec] = dict(fitness=FIT, ceiling=ceil, start_share=start_share, end_share=share(best, types, truth, fc), start_share_held=share(rk, types, truth, hc),
                                   end_share_held=share(best, types, truth, hc), start_fit=round(F(rk), 4), end_fit=round(bestf, 4), truth_fit=round(tf, 4), accepted=acc, minutes=round((time.time() - t0) / 60, 1),
                                   best_key={t: best[t] for t in types})
        print("P2 DONE", spec, {k: v for k, v in res["phase2"][spec].items() if k != "best_key"}, flush=True); json.dump(res, open(OUT, "w"), indent=1)
    pl = [s for s in res["phase2"] if s != "Dstream"]; res["gate_pass"] = sum(res["phase2"][s]["end_share"] >= res["phase2"][s]["start_share"] + 0.15 for s in pl) >= 3
    json.dump(res, open(OUT, "w"), indent=1); print("GATE", res["gate_pass"])
