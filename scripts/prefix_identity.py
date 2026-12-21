"""Pre-registered (NOTES 2026-11-23): is line-initial y/d+X the same word as X? Page co-occurrence vs identity and neighbour plants. -> data/out_prefix_identity.json"""
import sys, json, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts")]
from ivtff_parser import RAW_DIR, parse_ivtff
from near_repeats import ed1
ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
pages = []; real_tok = []; inter_tok = collections.defaultdict(list)
for pi, f in enumerate(ZL):
    words = []
    for l in f.loci:
        if l.locus_type != "P" or not l.words: continue
        for j, w in enumerate(l.words):
            idx = len(words); words.append(w)
            if j == 0 and not l.is_para_start and len(l.words) >= 3: real_tok.append((pi, idx, w))
            elif 0 < j < len(l.words) - 1: inter_tok[w].append((pi, idx))
    pages.append(words)
cnt = {w: len(v) for w, v in inter_tok.items()}
gfree = lambda w: w[:2] in ("ch", "sh") and not any(g in w for g in "ktpf")
V = {w for w, c in cnt.items() if c >= 5 and gfree(w)}
C = {x: [c for c in V if c != x and ed1(x, c) and 1 / 3 <= cnt[c] / cnt[x] <= 3] for x in V}
pc = [collections.Counter(p) for p in pages]
def score(pi, idx, X, comps):
    own = pages[pi][idx]; c = pc[pi]
    has = lambda w: (c[w] - (1 if w == own else 0)) > 0
    return float(has(X)) - float(np.mean([has(y) for y in comps]))
REAL = [(pi, idx, w[1:]) for pi, idx, w in real_tok if w[0] in "yd" and w[1:] in V and C[w[1:]]]
print("REAL tokens", len(REAL), "distinct X", len({x for *_, x in REAL}), "V", len(V))
rows = {"REAL": [(pi, score(pi, idx, X, C[X])) for pi, idx, X in REAL], "IDENTITY": [], "NEIGHBOUR": []}
rng = random.Random(0)
for d in range(10):
    for pi, idx, X in REAL:
        qi, qx = rng.choice(inter_tok[X]); rows["IDENTITY"].append((qi, score(qi, qx, X, C[X])))
        W = rng.choice(C[X]); qi, qx = rng.choice(inter_tok[W]); comps = [c for c in C[X] if c != W]
        if comps: rows["NEIGHBOUR"].append((qi, score(qi, qx, X, comps)))
mean = {k: float(np.mean([s for _, s in v])) for k, v in rows.items()}
byp = {k: collections.defaultdict(list) for k in rows}
for k, v in rows.items():
    for pi, s in v: byp[k][pi].append(s)
P = list(range(len(pages))); bs = collections.defaultdict(list); fs = []
for b in range(1000):
    smp = [rng.choice(P) for _ in P]; m = {}
    for k in rows:
        vals = [s for pi in smp for s in byp[k].get(pi, [])]; m[k] = np.mean(vals) if vals else np.nan
    for k in m: bs[k].append(m[k])
    bs["ID-NB"].append(m["IDENTITY"] - m["NEIGHBOUR"]); fs.append((m["REAL"] - m["NEIGHBOUR"]) / (m["IDENTITY"] - m["NEIGHBOUR"]) if m["IDENTITY"] != m["NEIGHBOUR"] else np.nan)
ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]
f = (mean["REAL"] - mean["NEIGHBOUR"]) / (mean["IDENTITY"] - mean["NEIGHBOUR"])
out = dict(n_real=len(REAL), mean=mean, ci={k: ci(v) for k, v in bs.items()}, f=f, f_ci=ci(fs))
out["power_gate"] = out["ci"]["ID-NB"][0] > 0
out["verdict"] = "void" if not out["power_gate"] else ("SAME" if out["f_ci"][0] > 0.5 else ("MERELY SIMILAR" if out["f_ci"][1] < 0.5 else "inconclusive"))
print(json.dumps({k: out[k] for k in ("n_real", "mean", "ci", "f", "f_ci", "power_gate", "verdict")}, indent=1))
json.dump(out, open(R / "data/out_prefix_identity.json", "w"), indent=1)
