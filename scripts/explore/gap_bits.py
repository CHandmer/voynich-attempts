"""POST-HOC scale estimate (2026-12-14): how much could 'post-gap words are line-start-like' save on the scoreboard?
Fit on even pages (sorted), score odd pages: first-glyph log-loss of post-gap words under P_I(f | previous word's last unit)
vs the lambda-mixture with P_S. Saving reported per gap word and per word of all paragraph text. -> reports/gap_bits.json"""
import sys, json, math, pathlib, collections
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
from gap_starts import parse, feats, dist, cdist, fitlam
R = HERE.parents[1]
P = parse(); pages = sorted(P); fit = pages[0::2]; held = pages[1::2]
tr = feats(P, fit, lambda i: True, "start"); te = feats(P, held, lambda i: True, "start")
V = sorted({f for d in (tr, te) for r in d for f, _ in d[r]}); S = dist(tr["S"], V); I = dist(tr["I"], V); pic = cdist(tr["I"], V)
pi = lambda f, pl: pic(f, pl) if pl else I[f]; lam = fitlam(tr["G"], lambda f, pl: S[f], pi)
base = [-math.log2(pi(f, pl)) for f, pl in te["G"]]; mix = [-math.log2(lam * S[f] + (1 - lam) * pi(f, pl)) for f, pl in te["G"]]
d = np.array(base) - np.array(mix); i = np.random.default_rng(0).integers(0, len(d), (2000, len(d))); ci = np.percentile(d[i].mean(1), [2.5, 97.5])
nw = sum(len([w for w in l if w != "|"]) for p in held for l in P[p])
res = dict(lam_fit=lam, n_gap_held=len(d), bits_per_gap_word=round(float(d.mean()), 3), ci=[round(float(x), 3) for x in ci],
           words_held=nw, bits_per_word_all=round(float(d.sum() / nw), 5), share_of_scoreboard_gap_0198=round(float(d.sum() / nw / 0.198), 3))
print(res); json.dump(res, open(R / "reports/gap_bits.json", "w"), indent=1)
