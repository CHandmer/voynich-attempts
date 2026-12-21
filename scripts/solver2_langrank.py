"""Solver v2 language selection check (CPU, own plants): does EM's bigram likelihood rank the true plaintext language first?
Stage-4 code (seed 4) on Latin and Italian plaintexts; EM with the letter-bigram prior of each closed-list language.
Prints raw EM log-likelihood per chunk token and the same minus the LM's own per-letter log-likelihood on its own text
(a crude entropy correction). -> data/decipher/s2langrank.json"""
import sys, json, pathlib, collections, numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import decipher as D, solver2 as S, plants as P
torch.set_num_threads(1)
G = R / "data/corpora/genre"
def genre(f): return D.clean(D.M.norm_words(open(G / f, encoding="utf-8").read()))
LMS = {"lat": D.vulgate, "ita": lambda: D.clean(D.corpus("Dante")), "gmh": lambda: D.clean(D.corpus("(gmh)")),
       "ces": lambda: D.clean(D.corpus("(ces_old)")), "oci": lambda: D.clean(D.corpus("(oci_old)")), "cat": lambda: D.clean(D.corpus("(cat_med)"))}
PLAIN = {"lat": lambda: D.clean(D.corpus("lat_med_herbal")), "ita": lambda: genre("ita_cucina.txt")}
lm = {}
for k, f in LMS.items():
    w = f(); b = S.Bigram(w); u = S.Units(b, w, 0, 0)
    # LM's own per-letter log-likelihood on the last 10% of its text (fitted on all: optimistic, same for every language)
    tail = w[-len(w) // 10:]; ll = n = 0
    for x in tail:
        a = b.BOS
        for c in x:
            if c in b.ix: j = b.ix[c]; ll += b.logp[a, j]; n += 1; a = j
        ll += b.logp[a, b.EOS]; n += 1
    lm[k] = (b, u, ll / n); print(k, "self ll/letter %.3f" % (ll / n), flush=True)
out = {}
for pk, pf in PLAIN.items():
    cw = P.stage4(pf(), seed=4)[0][:6000]
    inv = S.chunk_inventory(cw, K=2, min_count=12); lat = S.Lattice(cw, inv, K=2)
    for k, (b, u, self_ll) in lm.items():
        th, ll = S.em(lat, u, b, inv, restarts=8, iters=60, alpha_prior=0.3)
        e = float(ll.max()) / float(lat.cnt.sum()); out[f"{pk}<-{k}"] = dict(em_ll=e, self_ll=self_ll)
        print(f"plain {pk} LM {k}: EM ll/token {e:.3f}", flush=True)
        json.dump(out, open(D.OUT / "s2langrank.json", "w"), indent=1)
