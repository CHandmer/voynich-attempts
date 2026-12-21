"""Registered 2026-12-14 (NOTES): drawing-gap width (own-OCR boxes) vs line-start-likeness of the post-gap word."""
import re, sys, json, math, collections, pathlib
import numpy as np
from scipy.stats import spearmanr
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
from repeat_by_word import LISTS
from kober import units
from gap_starts import parse, feats, dist, fitlam
R = HERE.parents[1]
bx = collections.defaultdict(list)
for v in json.load(open(R / "site/data/boxes.json")).values():
    for f, loc, x0, y0, x1, y1 in v: bx[(f, str(loc))].append((x0, x1))
def clean(t):
    t = re.sub(r"<[^>]*>", "", t); t = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", t); t = re.sub(r"[{}'!*%$]", "", t)
    return [w for w in re.split(r"[.,\s]+", t) if w and "?" not in w]
rows = []; spans = collections.defaultdict(list)
for line in open(R / "data/raw/ZL3b-n.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"<(f\w+)\.(\d+),([@+*=&~]?)(\w)\w*>\s*(.*)", line)
    if not m or m.group(1) in LISTS or m.group(4) != "P": continue
    fr = sorted(bx.get((m.group(1), m.group(2)), []))
    if fr: spans[m.group(1)].append(fr[-1][1] - fr[0][0])
    if m.group(3) == "@" or "<%>" in m.group(5) or m.group(5).count("<->") != 1 or len(fr) < 2: continue
    a, b = m.group(5).split("<->"); wa, wb = clean(a), clean(b)
    if not wb or len(wa) + len(wb) < 3: continue
    rows.append((m.group(1), max(y[0] - x[1] for x, y in zip(fr, fr[1:])), wb[0], wa[-1] if wa else None))
P = parse(); gp = sorted(p for p in P if any("|" in l for l in P[p])); al = feats(P, gp, lambda i: True, "start"); V = sorted({f for r in al for f, _ in al[r]} | {units(r[2])[0] for r in rows})
S, I = dist(al["S"], V), dist(al["I"], V)
w_rel = np.array([g / np.median(spans[f]) for f, g, _, _ in rows]); w_px = np.array([g for _, g, _, _ in rows], float)
llr = np.array([math.log2(S[units(w)[0]] / I[units(w)[0]]) for _, _, w, _ in rows])
def perm_p(x, y, n=10000):
    r0 = spearmanr(x, y)[0]; rng = np.random.default_rng(0); null = np.array([spearmanr(rng.permutation(x), y)[0] for _ in range(n)]); return float(r0), float((np.abs(null) >= abs(r0)).mean())
res = dict(n=len(rows), rel=perm_p(w_rel, llr), px=perm_p(w_px, llr))
q = np.quantile(w_rel, [0, .25, .5, .75, 1]); res["quartiles_rel"] = [round(float(x), 3) for x in q]; res["by_quartile"] = []
for i in range(4):
    sel = [r for r, wr in zip(rows, w_rel) if q[i] <= wr <= q[i + 1]]; gx = [(units(r[2])[0], None) for r in sel]
    res["by_quartile"].append(dict(n=len(sel), median_px=float(np.median([r[1] for r in sel])), lam=fitlam(gx, lambda f, pl: S[f], lambda f, pl: I[f]),
                                   q=round(float(np.mean([r[2].startswith("q") for r in sel])), 3), ysd=round(float(np.mean([units(r[2])[0] in ("y", "s", "d") for r in sel])), 3)))
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/gap_width.json", "w"), indent=1)
