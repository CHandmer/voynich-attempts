"""Registered 2026-12-14 (NOTES): are -m/-g line ends (and t- line starts) physically tied to the page margins? Own-OCR boxes."""
import re, sys, json, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
from repeat_by_word import LISTS
from kober import units
R = HERE.parents[1]
bx = collections.defaultdict(list)
for v in json.load(open(R / "site/data/boxes.json")).values():
    for f, loc, x0, y0, x1, y1 in v: bx[(f, str(loc))].append((x0, x1))
rows = []
for line in open(R / "data/raw/ZL3b-n.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"<(f\w+)\.(\d+),([@+*=&~]?)(\w)\w*>\s*(.*)", line)
    if not m or m.group(1) in LISTS or m.group(4) != "P" or m.group(3) == "@": continue
    t = m.group(5)
    if "<%>" in t or "<$>" in t or "<->" in t: continue
    fr = bx.get((m.group(1), m.group(2)))
    if not fr: continue
    b = re.sub(r"<[^>]*>", "", t); b = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", b); b = re.sub(r"[{}'!*%$]", "", b)
    ws = [w for w in re.split(r"[.,\s]+", b) if w and "?" not in w]
    if len(ws) < 3: continue
    rows.append((m.group(1), min(x[0] for x in fr), max(x[1] for x in fr), units(ws[-1])[-1] in ("m", "g"), units(ws[0])[0] == "t"))
pg = collections.defaultdict(list)
for r in rows: pg[r[0]].append(r)
X = []
for p, L in pg.items():
    if len(L) < 4: continue
    mr = np.median([r[2] for r in L]); ml = np.median([r[1] for r in L]); sc = np.median([r[2] - r[1] for r in L])
    for r in L: X.append((p, (r[2] - mr) / sc, (r[1] - ml) / sc, r[3], r[4]))
P = np.array([x[0] for x in X]); OV = np.array([x[1] for x in X]); IN = np.array([x[2] for x in X]); E = np.array([x[3] for x in X]); T = np.array([x[4] for x in X])
groups = [np.flatnonzero(P == p) for p in np.unique(P)]; rng = np.random.default_rng(0)
def test(lab, val):
    obs = val[lab].mean() - val.mean(); null = []
    for _ in range(10000):
        lp = lab.copy()
        for g in groups: lp[g] = lab[rng.permutation(g)]
        null.append(val[lp].mean() - val.mean())
    null = np.array(null); return dict(obs=round(float(obs), 4), null=[round(float(null.mean()), 4), round(float(null.std()), 4)], p_two=float((np.abs(null - null.mean()) >= abs(obs - null.mean())).mean()))
res = dict(n_lines=len(X), n_pages=len(groups), n_end=int(E.sum()), n_t=int(T.sum()), Q1_end_overshoot=test(E, OV), Q2_t_indent=test(T, IN))
q = np.quantile(OV, [0, .2, .4, .6, .8, 1]); res["end_rate_by_overshoot_quintile"] = [round(float(E[(OV >= q[i]) & (OV <= q[i + 1])].mean()), 3) for i in range(5)]
res["overshoot_quintile_edges"] = [round(float(x), 3) for x in q]
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/margin_geom.json", "w"), indent=1)
