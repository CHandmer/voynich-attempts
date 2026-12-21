"""Split of the H&K decomposition-pattern ID (advisor 2026-12-02; registered NOTES before running). Distances to the 40 corpora on
(a) word LENGTH alone (distribution of word length in symbols), and (b) REPEAT PATTERN GIVEN LENGTH: sum over lengths L of
w_L * BD(pattern | L), w_L = VMS share of length L (lengths with < 30 VMS words pooled into >= that). VMS-B, Currier-like alphabet (and EVA).
200 bootstrap resamples of VMS words: report how often Hebrew (any of 3 corpora) is nearest, on each part.
Rule: 'the ID reads word length' if Hebrew is nearest on (a) in >= 80% of resamples and NOT on (b) in >= 50%; 'carries more than
length' if Hebrew is nearest on (b) in >= 80%. Validity reported on the 36 corpora with non-overlapping second samples."""
import sys, json, math, random, pathlib
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import hk_decomp as K
from vms.ivtff import parse
from ivtff_parser import load_comparison_corpora
def bdc(a, b):
    na, nb = sum(a.values()), sum(b.values())
    if not na or not nb: return 5.0
    return -math.log(sum(math.sqrt(a[k] / na * b[k] / nb) for k in a if k in b) or 1e-12)
def parts(words, cap):
    L = Counter(min(len(w), cap) for w in words); P = defaultdict(Counter)
    for w in words: P[min(len(w), cap)][tuple(sorted(Counter(w).values(), reverse=True))] += 1
    return L, P
def dist(v, r):
    (Lv, Pv), (Lr, Pr) = v, r; n = sum(Lv.values())
    return bdc(Lv, Lr), sum(Lv[l] / n * bdc(Pv[l], Pr[l]) for l in Lv)
C = load_comparison_corpora(min_tokens=20000); toks = {k: [w for w in v[1] if w] for k, v in C.items()}
vms = [w for l in parse(R / "data/raw/IT2a-n.txt") if l.ltype.startswith("P") and l.props.get("L") == "B" for w in l.words if w and "?" not in w][:K.N]
res = {"validity_36": None}
ok = n36 = 0
for k, t in toks.items():
    if len(t) < 2 * K.N: continue
    n36 += 1; v = K.dp(t[K.N:2 * K.N]); near = min(toks, key=lambda r: K.bd(v, K.dp(toks[r][:K.N]))); ok += near == k or any(k in s and near in s for s in K.SAME)
res["validity_36"] = f"{ok}/{n36}"
for alpha, f in (("Currier-like", K.currier), ("EVA", lambda w: tuple(w))):
    W = [f(w) for w in vms]; cnt = Counter(min(len(w), 99) for w in W); cap = max(l for l in cnt if sum(c for m, c in cnt.items() if m >= l) >= 30)
    refs = {k: parts([f(w) if alpha == "EVA" else tuple(w) for w in t[:K.N]], cap) for k, t in toks.items()}
    def ranks(ws):
        d = {k: dist(parts(ws, cap), r) for k, r in refs.items()}
        a = sorted(d, key=lambda k: d[k][0]); b = sorted(d, key=lambda k: d[k][1]); return a, b, d
    a, b, d = ranks(W); rng = random.Random(0); ha = hb = 0
    for _ in range(200):
        s = [rng.choice(W) for _ in W]; x, y, _ = ranks(s); ha += x[0] in K.HEB; hb += y[0] in K.HEB
    out = dict(cap=cap, length_top5=[(k, round(d[k][0], 4)) for k in a[:5]], length_hebrew_rank=next(i for i, k in enumerate(a) if k in K.HEB) + 1,
               pattern_top5=[(k, round(d[k][1], 4)) for k in b[:5]], pattern_hebrew_rank=next(i for i, k in enumerate(b) if k in K.HEB) + 1,
               boot_hebrew_nearest_length=ha / 200, boot_hebrew_nearest_pattern=hb / 200)
    out["verdict"] = ("reads word length" if ha / 200 >= 0.8 and hb / 200 < 0.5 else "carries more than length" if hb / 200 >= 0.8 else "mixed")
    res[alpha] = out; print(alpha, json.dumps(out), flush=True)
json.dump(res, open(R / "data/out_hk_split.json", "w"), indent=1); print(res["validity_36"])
