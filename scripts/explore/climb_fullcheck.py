"""(b) precheck (2026-12-11, advisor): on the four q=0.75 shuffled plants, does the TRUE key lead on the FULL fit objective (all fit blocks)?
Keys: truth, rank start, bigram-only MCMC key. Also times one block score. -> reports/climb_fullcheck.json"""
import os, sys, json, random, time, collections, pathlib
os.environ.setdefault("NE_NPERM", "2")
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE
R = MD.R; out = {}; S = NE.Scorer()
for spec, lmspec in [("fresh:ita", "Italian"), ("fresh:frm", "French"), ("fresh:enm", "English"), ("fresh:lat", "Latin")]:
    P, truth = MD.plant(spec, "one-to-one", 5); r7 = random.Random(7)
    P = {k: [r7.sample(l, len(l)) if r7.random() < 0.75 else list(l) for l in ls] for k, ls in P.items()}; fit, held = MD.split(P)
    lm = MD.LM(MD.lm_tokens(lmspec)); MD.MINC = 10; MD.SWAPS = 20; base = MD.solve(P, lm, seed=5, truth=truth, keep_keys=True)
    fc = collections.Counter(w for l in fit for w in l); types = [w for w, c in fc.most_common() if c >= 10]
    keys = dict(truth={t: truth[t] for t in types}, rank_start={t: lm.words[min(i, MD.V - 1)] for i, t in enumerate(types)}, bigram_only=base["keys"][base["best_chain"]])
    BL = [fit[i:i + NE.BLOCK] for i in range(0, len(fit) - NE.BLOCK + 1, NE.BLOCK)]; row = dict(n_blocks=len(BL))
    for kn, k in keys.items():
        t0 = time.time(); c = [NE.block_score(S, b, k, "bracket", seed=j) for j, b in enumerate(BL)]
        row[kn] = round(sum(a for a, _ in c) / sum(b for _, b in c) + NE.channel(fit, k), 4); row["sec_per_block"] = round((time.time() - t0) / len(BL), 3)
    out[spec] = row; print(spec, row, flush=True)
json.dump(out, open(R / "reports/climb_fullcheck.json", "w"), indent=1)
