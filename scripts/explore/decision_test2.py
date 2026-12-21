"""Registered 2026-12-13 (NOTES, "decision test v2, legal moves"). Fixes v1, whose candidates mostly duplicated words already used by other
types (96% at START). Each candidate is now a LEGAL move from the context key K: an unused word is a replacement; a word used by type u is a
swap (t gets w, u gets K[t]). Score = change in summed filler-RAW over the held blocks containing t or u, relative to K (per-block base
scores cached). -> reports/decision_test2.json"""
import os, sys, json, math, random, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK, filler_search as FS
LO, HI = 15, 20
C.MODE = "filler"; R = MD.R; OUT = R / os.environ.get("DT_OUT", "reports/decision_test2.json"); CTXS = os.environ.get("DT_CTX", "TRUE,START").split(",")   # basin v2: c0.25 etc. = that share of other types true, rest rank-match; LO, HI = 15, 20
ORDER = [("fresh:frm", "French"), ("fresh:enm", "English"), ("fresh:ita", "Italian"), ("fresh:lat", "Latin")]
def ci(x, B=2000):
    x = np.asarray(x, float); i = np.random.default_rng(0).integers(0, len(x), (B, len(x))); return [round(float(np.percentile(x[i].mean(1), q)), 3) for q in (2.5, 97.5)]
def p_top1(m, N, s):   # P(true word is best in a random candidate subset of size s containing it), m of N-1 rivals beat it
    s = min(s, N); return math.comb(N - 1 - m, s - 1) / math.comb(N - 1, s - 1) if N - 1 - m >= s - 1 else 0.0
if __name__ == "__main__":
    S = NE.Scorer(); res = {}; prev = json.load(open(R / "reports/decision_test.json")); LS = dict(SK.PLANTS)
    for cname in CTXS:   # TRUE arm on all plants first (French, English first), then START
      for spec, _ in ORDER:
        ls = LS[spec]; P0, truth = MD.plant(spec, "one-to-one", 5); P = SK.shuffle(P0, 0.75); fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
        types = [t for t, _ in fc.most_common()][:100]; HB = FS.blocks(held); lm = MD.LM(MD.lm_tokens(ls)); rk = {t: lm.words[i] for i, t in enumerate(types)}
        win = {t: lm.words[max(0, 5 * (i // 5) - LO):5 * (i // 5) + HI] for i, t in enumerate(types)}; samp = [r["type"] for r in prev[spec]["rows"]]
        has = {t: {j for j, b in enumerate(HB) if any(t in l for l in b)} for t in types}; res.setdefault(spec, dict(summary={}, rows=[])); rows = res[spec]["rows"]; out = res[spec]["summary"]
        if cname == "TRUE": K0 = {t: truth[t] for t in types}
        elif cname == "START": K0 = rk
        else:   # mixture: a fraction c of types true (seeded per plant and c), the rest rank-match, then made injective by keeping truth where they clash
            c = float(cname[1:]); g = set(random.Random(hash((spec, c)) % 2 ** 31).sample(types, int(round(c * len(types))))); K0 = {t: (truth[t] if t in g else rk[t]) for t in types}
            used = set(K0[t] for t in g); spare = iter(w for w in lm.words if w not in set(K0.values()))
            K0 = {t: (w if (t in g or w not in used) else next(spare)) for t, w in K0.items()}; assert len(set(K0.values())) == len(K0)
        for K in (K0,):
            base, _ = FS.raw(S, HB, K); owner = {w: u for u, w in K.items()}
            for t in samp:
                cands = [w for w in win[t] if w != K[t]] + ([K[t]] if K[t] in win[t] else []); jobs = []
                for w in win[t]:
                    k2 = dict(K); u = owner.get(w)
                    if w == K[t]: jobs.append((w, None, [])); continue
                    if u is not None and u != t: k2[u] = K[t]
                    k2[t] = w; J = sorted(has[t] | (has[u] if u in has else set())); jobs.append((w, k2, J))
                items = [NE.render(HB[j], k2, "filler")[0][:2] for w, k2, J in jobs if k2 for j in J]
                vals = iter(C.batch_lps(S, items)); d = {}
                for w, k2, J in jobs: d[w] = 0.0 if not k2 else float(sum(next(vals) - base[j] for j in J))
                # the true word's own score: in TRUE context K[t] is the truth (delta 0); in START it is a legal move like any other
                tw = truth[t]; N = len(win[t]); m = sum(d[w] > d[tw] for w in win[t] if w != tw)
                rows.append(dict(ctx=cname, type=t, true=tw, N=N, beaten_by=m, top1=m == 0, rankfrac=m / (N - 1), n_swaps=sum(1 for w in win[t] if owner.get(w) not in (None, t)),
                                 top1_by_size={s: round(p_top1(m, N, s), 3) for s in (5, 10, 20, 35)}, deltas={w: round(v, 3) for w, v in d.items()}))
                print(spec, cname, t, tw, "beaten_by", m, "of", N - 1, flush=True)
            R_ = [r for r in rows if r["ctx"] == cname]
            out[cname] = dict(n=len(R_), top1=[round(float(np.mean([r["top1"] for r in R_])), 3), ci([r["top1"] for r in R_])], rankfrac=[round(float(np.mean([r["rankfrac"] for r in R_])), 3), ci([r["rankfrac"] for r in R_])],
                              top1_by_size={s: round(float(np.mean([r["top1_by_size"][s] for r in R_])), 3) for s in (5, 10, 20, 35)}, chance_by_size={s: round(1 / s, 3) for s in (5, 10, 20, 35)})
            print("SUMMARY", spec, cname, out[cname], flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
