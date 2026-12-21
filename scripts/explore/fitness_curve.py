"""Registered 2026-12-12 (NOTES, "whole-key fitness curve"). Does whole-sparse-key LM fitness rise with the fraction of true bands
(rest deranged within 5-rank bands)? q=0.75 plants + Dstream. -> reports/fitness_curve.json"""
import os, sys, json, random, collections, pathlib, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C, sparse_key as SK
R = MD.R; FS = (0.0, 0.25, 0.5, 0.75, 1.0); REPS = 3; MODE = "bracket"
def keys_for(types, truth, rng):
    bands = [types[i:i + 5] for i in range(0, 100, 5)]; out = []
    for f in FS:
        for r in range(REPS if 0 < f < 1 else 1):
            true_b = set(rng.sample(range(len(bands)), int(round(f * len(bands))))); k = {}
            for bi, b in enumerate(bands):
                v = [truth[t] for t in b]
                k.update(zip(b, v if bi in true_b else v[1:] + v[:1]))
            out.append((f, r, k))
    return out
def score(S, lines, key):
    BL = [lines[i:i + NE.BLOCK] for i in range(0, len(lines) - NE.BLOCK + 1, NE.BLOCK)]; items = []; nw = []
    for b in BL:
        txt, spans, words = NE.render(b, key, MODE)[0]; items.append((txt, spans)); nw.append(len(words))
    return np.array(C.batch_lps(S, items)), np.array(nw, float)
if __name__ == "__main__":
    S = NE.Scorer(); out = {}; rng = random.Random(3); OUT = R / "reports/fitness_curve.json"
    runs = []
    for spec, ls in SK.PLANTS:
        P, truth = MD.plant(spec, "one-to-one", 5); runs.append((spec, SK.shuffle(P, 0.75), truth))
    lm = MD.LM(MD.lm_tokens("Latin")); P = SK.shuffle(MD.nulls_text("Dstream"), 0.75); fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
    runs.append(("Dstream", P, {t: lm.words[min(i, len(lm.words) - 1)] for i, (t, _) in enumerate(fc.most_common())}))
    for spec, P, truth in runs:
        fit, held = MD.split(P); fc = collections.Counter(w for l in fit for w in l); types = [t for t, _ in fc.most_common()][:100]
        rows = []; base = {}
        for f, r, k in keys_for(types, truth, rng):
            for part, L in (("fit", fit), ("held", held)):
                lp, nw = score(S, L, k)
                if f == 0.0: base[part] = (lp, nw)
                b0, n0 = base[part]; d = lp - b0; idx = np.random.default_rng(0).integers(0, len(d), (2000, len(d)))
                bs = d[idx].sum(1) / n0[idx].sum(1)
                rows.append(dict(f=f, rep=r, part=part, per_word=round(float(lp.sum() / nw.sum()), 4), minus_f0=round(float(d.sum() / n0.sum()), 4),
                                 ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]))
            print(spec, f, r, [(x["part"], x["minus_f0"], x["ci"]) for x in rows[-2:]], flush=True)
        out[spec] = rows; json.dump(out, open(OUT, "w"), indent=1)
