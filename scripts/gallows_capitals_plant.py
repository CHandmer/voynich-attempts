"""Planted-positive check for gallows_capitals.py (advisor 2026-12-05): rewrite k as new sign P at p's positional rates; can the registered test detect P->k?"""
import sys, re, json, random, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
toks = []; lineno = 0
for l in W.parse(R / "data/raw/ZL3b-n.txt"):
    if not l.ltype.startswith("P"): continue
    lineno = 1 if l.para_start else lineno + 1
    ws = [w for w in l.words if "?" not in w and "*" not in w]
    for i, w in enumerate(ws):
        toks.append((w, "pword" if lineno == 1 and i == 0 else "pline" if lineno == 1 else "line2" if lineno == 2 else "body"))
disp = lambda p: p in ("pword", "pline")
# replacement probability per k-token: display ~ p_rate/k_rate there; body small
kd = sum(w.count("k") for w, p in toks if disp(p)); kb = sum(w.count("k") for w, p in toks if p == "body")
pd = sum(w.count("p") for w, p in toks if disp(p)); pb = sum(w.count("p") for w, p in toks if p == "body")
qd, qb = min(1, pd / kd), min(1, pb / kb)
out = {}
for seed in range(3):
    rng = random.Random(seed); T = []
    for w, p in toks:
        if "k" in w and rng.random() < (qd if disp(p) else qb if p == "body" else qb): w = w.replace("k", "P", 1)
        T.append((w, p))
    lex = Counter(w for w, p in T if not disp(p))
    def hit(w, g, x):
        i = w.find(g); v = w[:i] + x + w[i + 1:]; return lex[v] >= 3
    gt = [(w, p) for w, p in T if "P" in w and (disp(p) or p == "body")]
    res = {}
    for x in ["k", "t", "p", "f", "d", "l"]:
        h = [(hit(w, "P", x), disp(p)) for w, p in gt]
        a = np.array([u for u, _ in h], float); lab = np.array([d for _, d in h]); obs = a[lab].mean() - a[~lab].mean()
        r2 = random.Random(1); cnt = 0
        for _ in range(1000):
            m = np.zeros(len(a), bool); m[r2.sample(range(len(a)), lab.sum())] = True; cnt += (a[m].mean() - a[~m].mean()) >= obs
        res[x] = dict(h_disp=float(a[lab].mean()), h_body=float(a[~lab].mean()), diff=float(obs), p=(cnt + 1) / 1001, n_disp=int(lab.sum()), n_body=int((~lab).sum()))
    best = max(res, key=lambda x: res[x]["h_disp"]); r = res[best]
    out[seed] = dict(best=best, detected=bool(best == "k" and r["diff"] >= 0.10 and r["p"] < 0.01), **r)
    print(seed, best, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, "DETECTED" if out[seed]["detected"] else "not detected")
json.dump(dict(rates=dict(qd=qd, qb=qb), runs=out), open(R / "reports/gallows_capitals_plant.json", "w"), indent=1)
