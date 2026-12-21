"""Do words resemble words written just before them more than words elsewhere? For each word on a paragraph line,
min edit distance to the words of the previous K lines on the same page vs. to K lines drawn from a random other
page in the same Currier language (null). Also exact-repeat and consecutive reduplication rates. Prose comparisons
use the same procedure with 'pages' = blocks of 30 lines."""
import sys, json, pathlib, random
import numpy as np
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from vms.ivtff import parse
from vms.stats import strip_gutenberg, normalize_text
K = 3; rng = random.Random(5)
def mind(w, pool):
    return min(Levenshtein.distance(w, x) for x in pool) if pool else None
def run(pages, groups):
    near, far, exact_n, exact_f = [], [], 0, 0; n = 0
    keys = list(pages)
    for pg, lines in pages.items():
        others = [k for k in keys if k != pg and groups[k] == groups[pg] and len(pages[k]) > K]
        if not others: continue
        for j in range(K, len(lines)):
            pool_n = [w for l in lines[j - K:j] for w in l]
            o = pages[rng.choice(others)]; s = rng.randrange(0, len(o) - K + 1); pool_f = [w for l in o[s:s + K] for w in l]
            for w in lines[j]:
                if len(w) < 3: continue
                a, b = mind(w, pool_n), mind(w, pool_f)
                if a is None or b is None: continue
                near.append(a); far.append(b); exact_n += a == 0; exact_f += b == 0; n += 1
    near, far = np.array(near), np.array(far)
    return dict(n=n, mean_near=near.mean(), mean_far=far.mean(), exact_near=exact_n / n, exact_far=exact_f / n,
                within1_near=float((near <= 1).mean()), within1_far=float((far <= 1).mean()))
def redup(lines):
    c = t = 0
    for l in lines:
        for a, b in zip(l, l[1:]): t += 1; c += a == b
    return c / t
L = parse(R / "data/raw/ZL3b-n.txt")
pages, grp = {}, {}
for l in L:
    if not l.ltype.startswith("P"): continue
    ws = [w for w in l.words if "?" not in w]
    if ws: pages.setdefault(l.page, []).append(ws); grp[l.page] = l.props.get("L")
res = {"VMS": {**run(pages, grp), "redup": redup([x for v in pages.values() for x in v])}}
for k, f in [("Latin Pliny", "pliny_norm.txt"), ("Spanish Quijote", "pg2000.txt"), ("Italian Dante", "pg1012.txt"), ("German Faust", "pg2229.txt")]:
    t = strip_gutenberg(open(R / "data/corpora" / f, encoding="utf-8", errors="ignore").read())
    ls = [normalize_text(x) for x in t.split("\n")]; ls = [x for x in ls if x][:3000]
    pg = {i: ls[i:i + 30] for i in range(0, len(ls), 30)}
    res[k] = {**run(pg, {i: 0 for i in pg}), "redup": redup(ls)}
for k, v in res.items():
    print(f"{k:16s} n={v['n']:6d} exact near/far {v['exact_near']:.3f}/{v['exact_far']:.3f} (x{v['exact_near']/v['exact_far']:.2f})  "
          f"<=1 edit {v['within1_near']:.3f}/{v['within1_far']:.3f} (x{v['within1_near']/v['within1_far']:.2f})  mean d {v['mean_near']:.2f}/{v['mean_far']:.2f}  redup {v['redup']:.4f}")
json.dump(res, open(R / "data/out_local_similarity.json", "w"), indent=1, default=float)
