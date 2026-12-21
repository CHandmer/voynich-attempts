"""Line-position effects. For words at line start / middle / end, compare distributions of (a) the first glyph,
(b) the last glyph, (c) word identity, via Jensen-Shannon divergence (bits) and a label-shuffle null
(positions permuted within each text). Comparison: prose texts with arbitrary (typesetting) line breaks.
Voynich: paragraph lines (P*) of ZL, excluding paragraph-first lines for the 'start' set to avoid gallows effect,
reported separately."""
import sys, json, pathlib, re, random, math
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from vms.ivtff import parse
from vms.stats import strip_gutenberg, normalize_text
def jsd(a, b):
    ka = set(a) | set(b); na, nb = sum(a.values()), sum(b.values())
    out = 0
    for k in ka:
        p, q = a.get(k, 0) / na, b.get(k, 0) / nb; m = (p + q) / 2
        if p: out += 0.5 * p * math.log2(p / m)
        if q: out += 0.5 * q * math.log2(q / m)
    return out
def measure(lines, feat):
    S, M, E = Counter(), Counter(), Counter()
    for ws in lines:
        if len(ws) < 3: continue
        S[feat(ws[0])] += 1; E[feat(ws[-1])] += 1
        for w in ws[1:-1]: M[feat(w)] += 1
    return jsd(S, M), jsd(E, M)
def null(lines, feat, n=20, seed=1):
    rng = random.Random(seed); flat = [w for ws in lines for w in ws]; lens = [len(ws) for ws in lines]; out = []
    for _ in range(n):
        rng.shuffle(flat); it = iter(flat); out.append(measure([[next(it) for _ in range(k)] for k in lens], feat))
    return np.mean(out, 0)
feats = {"first_glyph": lambda w: w[0], "last_glyph": lambda w: w[-1], "word": lambda w: w}
L = parse(R / "data/raw/ZL3b-n.txt")
vms = [[w for w in l.words if "?" not in w] for l in L if l.ltype.startswith("P") and l.locus and l.text]
vms_np = [[w for w in l.words if "?" not in w] for l in L if l.ltype == "P0" or l.ltype == "P1"]
texts = {"VMS paragraphs": [ws for ws in vms if ws],
         "VMS continuation lines": [[w for w in l.words if "?" not in w] for l in L if l.ltype.startswith("P") and not l.para_start],
         "VMS paragraph-first lines": [[w for w in l.words if "?" not in w] for l in L if l.ltype.startswith("P") and l.para_start]}
for k, f in [("Latin Pliny", "pliny_norm.txt"), ("Italian Dante (verse)", "pg1012.txt"), ("Spanish Quijote", "pg2000.txt"), ("German Faust (verse)", "pg2229.txt")]:
    t = strip_gutenberg(open(R / "data/corpora" / f, encoding="utf-8", errors="ignore").read())
    ls = [normalize_text(x) for x in t.split("\n")]; ls = [x for x in ls if len(x) >= 3][:6000]
    texts[k] = ls
res = {}
for k, ls in texts.items():
    res[k] = {}
    for fn, f in feats.items():
        s, e = measure(ls, f); ns, ne = null(ls, f, 10)
        res[k][fn] = dict(start=s, end=e, null_start=ns, null_end=ne)
    print(f"{k:24s} lines={len(ls):5d} " + "  ".join(f"{fn}: start {v['start']:.3f} (null {v['null_start']:.3f}) end {v['end']:.3f} (null {v['null_end']:.3f})" for fn, v in res[k].items() if fn != "word"))
# which glyphs drive it in VMS
S, M, E = Counter(), Counter(), Counter()
for ws in texts["VMS continuation lines"]:
    if len(ws) < 3: continue
    S[ws[0][0]] += 1; E[ws[-1][-1]] += 1
    for w in ws[1:-1]: M[w[0]] += 1
nS, nM = sum(S.values()), sum(M.values())
print("VMS continuation-line first-glyph enrichment (start/mid):", sorted(((g, round(S[g] / nS / (M[g] / nM + 1e-9), 2)) for g in S if S[g] > 30), key=lambda x: -x[1])[:8])
json.dump(res, open(R / "data/out_line_position.json", "w"), indent=1)
