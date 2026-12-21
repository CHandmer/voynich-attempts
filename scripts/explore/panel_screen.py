"""Registered 2026-12-13 (NOTES, "adversarial panel screen"). Candidate fitnesses scored on HELD blocks for the true key and a panel of
wrong keys, most of them optimised by earlier searches. A fitness passes if the truth beats every panel key on >= 3 of 4 plants.
No search is run. -> reports/panel_screen.json"""
import sys, json, math, collections, pathlib, random
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK, filler_search as FS
C.MODE = "filler"; R = MD.R; OUT = R / "reports/panel_screen.json"
FRAME = " ".join([NE.FILLER] * 4)
def unigram(S, words, cache):
    new = [w for w in set(words) if w not in cache]
    items = [(FRAME + " " + w + " " + FRAME + "\n", [(len(FRAME) + 1, len(FRAME) + 1 + len(w))]) for w in new]
    for w, v in zip(new, C.batch_lps(S, items) if items else []): cache[w] = v
def fitnesses(S, HB, key, cache, logf):
    raw, n = FS.raw(S, HB, key); order, _ = FS.order(S, HB, key)
    words = [[key[w] for l in b for w in l if w in key] for b in HB]; unigram(S, [w for ws in words for w in ws], cache)
    U = np.array([sum(cache[w] for w in ws) for ws in words]); Fq = np.array([sum(logf(w) for w in ws) for ws in words])
    return {"raw": raw, "order": order, "raw_minus_lmunigram": raw - U, "raw_minus_reffreq": raw - Fq}, n
def boot(d, n, B=2000):
    i = np.random.default_rng(0).integers(0, len(d), (B, len(d))); bs = d[i].sum(1) / n[i].sum(1); return [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]
if __name__ == "__main__":
    S = NE.Scorer(); res = {}; fsr = json.load(open(R / "reports/filler_search.json")); b1 = json.load(open(R / "reports/band_search.json")); b2 = json.load(open(R / "reports/band_search2.json"))
    for spec, ls in SK.PLANTS:
        P0, truth = MD.plant(spec, "one-to-one", 5); P = SK.shuffle(P0, 0.75); fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
        types = [t for t, _ in fc.most_common()][:100]; HB = FS.blocks(held); lm = MD.LM(MD.lm_tokens(ls)); rk = {t: lm.words[i] for i, t in enumerate(types)}
        cnt = collections.Counter(MD.lm_tokens(ls)); tot = sum(cnt.values()); logf = lambda w: math.log((cnt[w] + 0.5) / (tot + 0.5 * len(cnt)))
        MD.MINC = 10; MD.SWAPS = 20; sol = MD.solve(P, lm, seed=5, truth=truth, keep_keys=True); bk = sol["keys"][sol["best_chain"]]; bk = {t: bk.get(t, rk[t]) for t in types}
        bands = [types[i:i + 5] for i in range(0, 100, 5)]; der = {}
        for b in bands:
            v = [truth[t] for t in b]; der.update(zip(b, v[1:] + v[:1]))
        panel = {"truth": {t: truth[t] for t in types}, "rank_match": rk, "bigram_search": bk, "band_derangement": der,
                 "filler_search_opt": fsr["phase2"][spec]["best_key"], "band_v1_B_opt": b1["B"][spec]["key"], "band_v2_B_opt": b2["B"][spec]["key"]}
        cache = {}; sc = {nm: fitnesses(S, HB, k, cache, logf) for nm, k in panel.items()}; n = sc["truth"][1]; out = {}
        for f in sc["truth"][0]:
            t = sc["truth"][0][f]; row = {}
            for nm in panel:
                if nm == "truth": continue
                v, m = sc[nm][0][f], sc[nm][1]; d = t.sum() / n.sum() - v.sum() / m.sum()
                i = np.random.default_rng(0).integers(0, len(t), (2000, len(t))); bs = t[i].sum(1) / n[i].sum(1) - v[i].sum(1) / m[i].sum(1)
                row[nm] = [round(float(d), 4), [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]]
            out[f] = dict(truth=round(float(t.sum() / n.sum()), 4), truth_minus=row, truth_beats_all=all(r[0] > 0 for r in row.values()))
            print(spec, f, out[f]["truth_beats_all"], {k: r[0] for k, r in row.items()}, flush=True)
        res[spec] = out; json.dump(res, open(OUT, "w"), indent=1)
    res["pass"] = {f: sum(res[s][f]["truth_beats_all"] for s, _ in SK.PLANTS) >= 3 for f in res[SK.PLANTS[0][0]]}
    json.dump(res, open(OUT, "w"), indent=1); print("PASS", res["pass"])
