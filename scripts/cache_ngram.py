"""POST-HOC: does a cache (recent-history) n-gram explain the transformer's excess? p = (1-l)*KN_global + l*KN_cache,
KN_cache = 4-gram KN over the previous W characters of the test stream (rebuilt every 200 chars), lambda and W
chosen on the validation stream. Reports held-out bpc vs global best n-gram and the transformer (from out_longrange.json)."""
import sys, json, pathlib, math
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
import longrange as LR
def cache_bpc(kn, tr, te, W, lam, n=4, step=200):
    full = tr[-W:] + te; off = W; s = 0.0; cache = None
    for i in range(off, len(full)):
        if (i - off) % step == 0: cache = LR.KN(full[i - W:i], n)
        ctx = full[max(0, i - kn.N + 1):i]; pg = kn.prob(ctx, full[i])
        pc = cache.prob(full[max(0, i - n + 1):i], full[i]) if full[i] in cache.V else 0.0
        s -= math.log2((1 - lam) * pg + lam * pc)
    return s / len(te)
LRres = json.load(open(R / "data/out_longrange.json")); res = {}
total = sum(len(b) for _, b in LR.vms_blocks())
for name, blocks in [("VMS", LR.vms_blocks()), ("Italian", LR.lang_blocks("pg1012.txt", total)), ("Spanish", LR.lang_blocks("pg2000.txt", total)), ("English", LR.lang_blocks("pg10.txt", total))]:
    tr, va, te = LR.join(blocks, {"train"}), LR.join(blocks, {"val"}), LR.join(blocks, {"test"})
    nb = LRres[name]["best_n"]; kn = LR.KN(tr, nb)
    best = None
    for W in (1000, 4000):
        for lam in (0.1, 0.2, 0.35):
            v = cache_bpc(kn, tr, va[:12000], W, lam)
            if best is None or v < best[0]: best = (v, W, lam)
    _, W, lam = best
    t = cache_bpc(kn, tr, te, W, lam)
    r = dict(best_ngram=LRres[name]["best_ngram"], cache=t, W=W, lam=lam, tf=LRres[name]["tf_mean"])
    r["gap_closed"] = (r["best_ngram"] - t) / (r["best_ngram"] - r["tf"]) if r["best_ngram"] > r["tf"] else None
    res[name] = r
    print(f"{name:8s} ngram {r['best_ngram']:.3f}  cache-ngram {t:.3f} (W={W}, lam={lam})  transformer {r['tf']:.3f}  gap closed by cache: {r['gap_closed']}", flush=True)
json.dump(res, open(R / "data/out_cache_ngram.json", "w"), indent=1)
