"""Registered 2026-12-13 (NOTES, "decision-level vocabulary test"). For sampled types whose true word is in the frequency window, every
window word is substituted and scored on the held blocks containing the type, in TRUE and START (rank-match) contexts; plus a rare-word
adversary key. -> reports/decision_test.json"""
import sys, json, math, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK, filler_search as FS, panel_screen as PS
C.MODE = "filler"; R = MD.R; OUT = R / "reports/decision_test.json"; NT = 30; LO, HI = 15, 20; FITS = ("raw", "reffreq", "unigram")
def ci(x, B=2000):
    x = np.asarray(x, float); i = np.random.default_rng(0).integers(0, len(x), (B, len(x))); return [round(float(np.percentile(x[i].mean(1), q)), 3) for q in (2.5, 97.5)]
if __name__ == "__main__":
    S = NE.Scorer(); res = {}
    for spec, ls in SK.PLANTS:
        P0, truth = MD.plant(spec, "one-to-one", 5); P = SK.shuffle(P0, 0.75); fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
        types = [t for t, _ in fc.most_common()][:100]; HB = FS.blocks(held); lm = MD.LM(MD.lm_tokens(ls)); rk = {t: lm.words[i] for i, t in enumerate(types)}
        tk = {t: truth[t] for t in types}; cnt = collections.Counter(MD.lm_tokens(ls)); tot = sum(cnt.values()); logf = lambda w: math.log((cnt[w] + 0.5) / (tot + 0.5 * len(cnt)))
        win = {t: lm.words[max(0, 5 * (i // 5) - LO):5 * (i // 5) + HI] for i, t in enumerate(types)}; cache = {}
        elig = [t for t in types if truth[t] in win[t]]; samp = [elig[i] for i in np.linspace(0, len(elig) - 1, min(NT, len(elig))).astype(int)]
        PS.unigram(S, [w for t in samp for w in win[t]], cache); rows = []
        for t in samp:
            Bt = [b for b in HB if any(t in l for l in b)]; nt = sum(l.count(t) for b in Bt for l in b); row = dict(type=t, true=truth[t], ncand=len(win[t]), blocks=len(Bt), tokens=nt,
                rarest_is_true=min(win[t], key=lambda w: (cnt[w], w)) == truth[t])
            for cname, K in (("TRUE", tk), ("START", rk)):
                items = []
                for w in win[t]:
                    k2 = dict(K); k2[t] = w
                    for b in Bt: txt, spans, _ = NE.render(b, k2, "filler")[0]; items.append((txt, spans))
                v = np.array(C.batch_lps(S, items)).reshape(len(win[t]), len(Bt)).sum(1)
                sc = {"raw": v, "reffreq": v - nt * np.array([logf(w) for w in win[t]]), "unigram": v - nt * np.array([cache[w] for w in win[t]])}
                ti = win[t].index(truth[t])
                for f in FITS:
                    s = sc[f]; row[f"{cname}_{f}_top1"] = bool(s.argmax() == ti); row[f"{cname}_{f}_rankfrac"] = float((s > s[ti]).sum() / (len(s) - 1))
            rows.append(row); print(spec, t, truth[t], {k: v for k, v in row.items() if k.endswith("top1")}, flush=True)
        # rare-word adversary
        used, adv = set(), {}
        for t in types:
            w = min((w for w in win[t] if w not in used), key=lambda w: (cnt[w], w)); adv[t] = w; used.add(w)
        sc_t, n = PS.fitnesses(S, HB, tk, cache, logf); sc_a, m = PS.fitnesses(S, HB, adv, cache, logf); advr = {}
        for f, g in (("raw", "raw"), ("reffreq", "raw_minus_reffreq"), ("unigram", "raw_minus_lmunigram")):
            a, b = sc_t[g], sc_a[g]; i = np.random.default_rng(0).integers(0, len(a), (2000, len(a))); bs = a[i].sum(1) / n[i].sum(1) - b[i].sum(1) / m[i].sum(1)
            advr[f] = [round(float(a.sum() / n.sum() - b.sum() / m.sum()), 4), [round(float(np.percentile(bs, q)), 4) for q in (2.5, 97.5)]]
        summ = dict(n_types=len(rows), chance=round(float(np.mean([1 / r["ncand"] for r in rows])), 3), rarest_top1=round(float(np.mean([r["rarest_is_true"] for r in rows])), 3),
                    rarest_ci=ci([r["rarest_is_true"] for r in rows]), truth_minus_rare_adversary=advr)
        for c in ("TRUE", "START"):
            for f in FITS:
                x = [r[f"{c}_{f}_top1"] for r in rows]; summ[f"{c}_{f}_top1"] = [round(float(np.mean(x)), 3), ci(x)]; summ[f"{c}_{f}_rankfrac"] = round(float(np.mean([r[f"{c}_{f}_rankfrac"] for r in rows])), 3)
        res[spec] = dict(summary=summ, rows=rows); print("SUMMARY", spec, summ, flush=True); json.dump(res, open(OUT, "w"), indent=1)
    res["usable"] = {f: dict(a=sum(res[s]["summary"][f"START_{f}_top1"][1][0] > max(res[s]["summary"]["chance"], res[s]["summary"]["rarest_top1"]) for s, _ in SK.PLANTS),
                         b=sum(res[s]["summary"]["truth_minus_rare_adversary"][f][0] > 0 for s, _ in SK.PLANTS)) for f in FITS}
    json.dump(res, open(OUT, "w"), indent=1); print("USABLE", res["usable"])
