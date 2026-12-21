"""Registered 2026-12-12 (NOTES, "band-constrained permutation search"). Stage A: within-band permutation with oracle band vocabulary.
Stage B: band windows from the reference corpus. Filler rendering, RAW fitness, greedy coordinate ascent. -> reports/band_search.json"""
import os, sys, json, random, collections, pathlib, time, itertools
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK, filler_search as FS
R = MD.R; OUT = R / os.environ.get("BS_OUT", "reports/band_search.json"); NB = int(os.environ.get("BS_NB", 48)); HALVES = os.environ.get("BS_HALVES") == "1"; FIT = os.environ.get("BS_FIT", "raw"); STAGES = os.environ.get("BS_STAGES", "AB")   # v3 (2026-12-13): ORDER fitness option, stage selection   # v2 (2026-12-12): all blocks + split-half acceptance
LOGF = None   # v4 (2026-12-13): "reffreq" = RAW minus log reference-corpus frequency of each decoded word (set per plant)
def FN(S, B, k):
    if FIT == "order": return FS.order(S, B, k)
    v, n = FS.raw(S, B, k)
    if FIT == "reffreq": v = v - np.array([sum(LOGF(k[w]) for l in b for w in l if w in k) for b in B])
    return v, n
def share(k, types, truth, cnt): return round(sum(cnt[t] for t in types if k.get(t) == truth.get(t)) / sum(cnt[t] for t in types), 4)
def heldcmp(S, HB, ka, kb):
    a, n = FN(S, HB, ka); b, m = FN(S, HB, kb); d = a.sum() / n.sum() - b.sum() / m.sum(); i = np.random.default_rng(0).integers(0, len(a), (2000, len(a)))
    bs = a[i].sum(1) / n[i].sum(1) - b[i].sum(1) / m[i].sum(1); return [round(float(d), 4), [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]]
def ascend(S, BL, key, bands, moves_fn, sweeps, log):
    def F(k):
        v, n = FN(S, BL, k); return float(v.sum() / n.sum()), np.array([v[0::2].sum() / n[0::2].sum(), v[1::2].sum() / n[1::2].sum()])
    cur, h = F(key); n_eval = 0
    for sw in range(sweeps):
        for bi, band in enumerate(bands):
            for k2 in moves_fn(key, bi, band):
                f2, h2 = F(k2); n_eval += 1
                if ((h2 > h).all() if HALVES else f2 > cur): key, cur, h = k2, f2, h2
        log(sw, cur, key)
    return key, cur, n_eval
def swaps(key, bi, band):
    for a, b in itertools.combinations(band, 2):
        k2 = dict(key); k2[a], k2[b] = key[b], key[a]; yield k2
if __name__ == "__main__":
    S = NE.Scorer(); res = {"A": {}, "B": {}}; RUNS = FS.runs()
    for spec, ls, P, truth in RUNS:
        fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l); hc = collections.Counter(w for l in held for w in l)
        types = [t for t, _ in fc.most_common()][:100]; bands = [types[i:i + 5] for i in range(0, 100, 5)]
        BLall = FS.blocks(fit); BL = [BLall[i] for i in np.linspace(0, len(BLall) - 1, min(NB, len(BLall))).astype(int)]; HB = FS.blocks(held)[:60]
        lm = MD.LM(MD.lm_tokens(ls)); rk = {t: lm.words[i] for i, t in enumerate(types)}; tk = {t: truth[t] for t in types}
        _c = collections.Counter(MD.lm_tokens(ls)); _T = sum(_c.values()); LOGF = lambda w, _c=_c, _T=_T: float(np.log((_c[w] + 0.5) / (_T + 0.5 * len(_c))))
        # ---- Stage A
        rr = random.Random(5); start = {}
        for b in bands:
            v = [truth[t] for t in b]; rr.shuffle(v); start.update(zip(b, v))
        t0 = time.time(); lg = lambda sw, cur, k: print("A", spec, sw, round(cur, 4), share(k, types, truth, fc), round(time.time() - t0), flush=True)
        endA, fA, neA = ascend(S, BL, dict(start), bands, swaps, 3, lg)
        res["A"][spec] = dict(start_share_fit=share(start, types, truth, fc), end_share_fit=share(endA, types, truth, fc), start_share_held=share(start, types, truth, hc),
                              end_share_held=share(endA, types, truth, hc), end_fit=round(fA, 4), truth_fit=round((lambda v: float(v[0].sum() / v[1].sum()))(FN(S, BL, tk)), 4),
                              held_end_minus_truth=heldcmp(S, HB, endA, tk), held_end_minus_start=heldcmp(S, HB, endA, start), evals=neA, minutes=round((time.time() - t0) / 60, 1))
        print("A DONE", spec, res["A"][spec], flush=True); json.dump(res, open(OUT, "w"), indent=1)
        # ---- Stage B
        if "B" not in STAGES: continue
        win = [lm.words[max(0, 5 * b - 5):5 * b + 10] for b in range(20)]
        ceil = share({t: truth[t] for bi, b in enumerate(bands) for t in b if truth[t] in win[bi]}, types, truth, fc)
        def movesB(key, bi, band):
            yield from swaps(key, bi, band)
            used = set(key.values())
            for t in band:
                for w in win[bi]:
                    if w not in used: k2 = dict(key); k2[t] = w; yield k2
        t0 = time.time(); lg = lambda sw, cur, k: print("B", spec, sw, round(cur, 4), share(k, types, truth, fc), round(time.time() - t0), flush=True)
        endB, fB, neB = ascend(S, BL, dict(rk), bands, movesB, 2, lg)
        res["B"][spec] = dict(ceiling=ceil, start_share_fit=share(rk, types, truth, fc), end_share_fit=share(endB, types, truth, fc), start_share_held=share(rk, types, truth, hc),
                              end_share_held=share(endB, types, truth, hc), start_fit=round((lambda v: float(v[0].sum() / v[1].sum()))(FN(S, BL, rk)), 4), end_fit=round(fB, 4),
                              held_end_minus_start=heldcmp(S, HB, endB, rk), evals=neB, minutes=round((time.time() - t0) / 60, 1), key={t: endB[t] for t in types})
        print("B DONE", spec, {k: v for k, v in res["B"][spec].items() if k != "key"}, flush=True); json.dump(res, open(OUT, "w"), indent=1)
    pl = [s for s, _ in SK.PLANTS]
    res["A_pass"] = sum(res["A"][s]["end_share_held"] - res["A"][s]["start_share_held"] >= 0.15 for s in pl) >= 3
    res["B_pass"] = None if "B" not in STAGES else sum(res["B"][s]["end_share_held"] - res["B"][s]["start_share_held"] >= 0.10 for s in pl) >= 3
    json.dump(res, open(OUT, "w"), indent=1); print("A_PASS", res["A_pass"], "B_PASS", res["B_pass"])
