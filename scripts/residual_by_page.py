"""Pre-registered (NOTES.md, exploratory): per-page adjacency residual. -> data/out_residual_by_page.json"""
import sys, json, pathlib, zlib, math
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_checks as MC, minimal_order_types as MT
OWN = MC.OWN; T, _ = MT.page_types(OWN); MODEL = {s: {} for s in range(6)}; fold_of = {}
for fold in range(3):
    HELD = {k: v for k, v in OWN.items() if zlib.crc32(k.encode()) % 3 == fold}; TRAIN = {k: v for k, v in OWN.items() if k not in HELD}
    for k in HELD: fold_of[k] = fold
    for j in range(2):
        TR = {k: v for k, v in TRAIN.items() if T[k] == j}; HE = {k: v for k, v in HELD.items() if T[k] == j}
        kE, kS = MC.keyfns(TR, 2); C, Fs, Fe = MC.calibrate(TR, kE, kS)
        for s in range(6): MODEL[s].update(MC.gen(HE, C, kE, kS, Fs, Fe, s))
    print("fold", fold, "done", flush=True)
def pairs(ls): return [(a, b) for l in ls for a, b in zip(l, l[1:]) if len(a) > 2 and len(b) > 2]
allp = [p for k in OWN for p in pairs(OWN[k])]; top = {w for w, _ in Counter([a for a, _ in allp] + [b for _, b in allp]).most_common(50)}
f = lambda w: w if w in top else "UNK"
def pmi_table(P):
    c = Counter((f(a), f(b)) for a, b in P); n = sum(c.values()); L = Counter(); Rr = Counter()
    for (a, b), v in c.items(): L[a] += v; Rr[b] += v
    return lambda a, b: math.log2((c[(a, b)] + 0.5) * n / ((L[a] + 1) * (Rr[b] + 1)))
pv = pmi_table(allp); pm = pmi_table([p for s in range(6) for k in OWN for p in pairs(MODEL[s][k])])
ex, noise = {}, {}
for k in OWN:
    rp = pairs(OWN[k])
    if len(rp) < 10: continue
    real = np.mean([pv(f(a), f(b)) for a, b in rp]); per = [np.mean([pm(f(a), f(b)) for a, b in pairs(MODEL[s][k])] or [0]) for s in range(6)]
    ex[k] = (real, float(np.mean(per)), len(rp)); noise[k] = per
keys = sorted(ex); d = np.array([ex[k][0] - ex[k][1] for k in keys]); w = np.array([ex[k][2] for k in keys]); contrib = d * w
def topshare(c): c = np.sort(c)[::-1]; return float(c[: max(1, len(c) // 10)].sum() / c.sum()) if c.sum() > 0 else float("nan")
# null (deviation from the pre-registered sign-flip null, fixed before results): the same mean excess spread evenly over pages, plus per-page noise
# estimated from model-vs-model splits (3 seeds vs the other 3), scaled by sqrt(2) for comparing 1 real ordering to a 6-reordering mean... kept conservative at 1x
real_share = topshare(contrib); rng = np.random.default_rng(0); null = []; dm = float(np.average(d, weights=w))
for _ in range(1000):
    nz = []
    for k in keys:
        s_ = rng.permutation(6); nz.append(np.mean([noise[k][i] for i in s_[:3]]) - np.mean([noise[k][i] for i in s_[3:]]))
    null.append(topshare((dm + np.array(nz)) * w))
null = np.array(null)
order = np.argsort(-contrib)
out = dict(n_pages=len(keys), total=float(contrib.sum()), top10_share=real_share, null_p99=float(np.percentile(null, 99)) if len(null) else None,
           frac_positive=float((d > 0).mean()), by_fold={fo: float(contrib[[fold_of[k] == fo for k in keys]].sum()) for fo in range(3)},
           per_page={k: [round(float(x), 4) for x in (ex[k][0] - ex[k][1], ex[k][2])] for k in keys}, mean_excess=dm, null_mean=float(null.mean()),
           top_pages=[dict(scan=keys[i], excess=round(float(d[i]), 3), pairs=int(w[i]), type=int(T[keys[i]]), fold=fold_of[keys[i]]) for i in order[:15]])
out["verdict"] = "concentrated" if out["null_p99"] is not None and real_share > out["null_p99"] else "diffuse"
print(json.dumps({k: v for k, v in out.items() if k != "top_pages"}, indent=1)); [print(x) for x in out["top_pages"]]
json.dump(out, open(D / "out_residual_by_page.json", "w"), indent=1)
