"""Pre-registered 2026-12-16 (NOTES): I(prefix; suffix | core) with a core-stratified permutation null. Train folios, ZL external."""
import sys, json, math, random, pathlib
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R)]
from vms.ivtff import parse
from vms.streams import _sp
split0 = json.load(open(R / "data/ocr/split/folio_split.json"))
UN = ("cth", "ckh", "cph", "cfh", "ch", "sh", "qo")
import os
BYDIA = os.environ.get("BY_DIALECT") == "1"   # post-hoc check (2026-12-16): strata = core x Currier language
W = [(w, l.props.get("L", "?")) for l in parse(R / "data/raw/ZL3b-n.txt") if l.ltype.startswith("P") and _sp(l.page, split0) == "train" for w in l.words if "?" not in w and "*" not in w and len(w) >= 6]
rows = []
for w, lang in W:
    p = next((u for u in UN if w.startswith(u)), w[0]); core = w[len(p):-2]
    if len(core) >= 2: rows.append((p, (core, lang) if BYDIA else core, w[-2:]))
cc = Counter(c for _, c, _ in rows); strata = defaultdict(list)
for p, c, s in rows:
    if cc[c] >= 20: strata[c].append((p, s))
N = sum(len(v) for v in strata.values())
def cmi(st):
    tot = 0.0; cells = Counter()
    for c, v in st.items():
        n = len(v); pc = Counter(p for p, _ in v); sc = Counter(s for _, s in v); j = Counter(v); cells.update(j)
        tot += (n / N) * sum(k / n * math.log2(k * n / (pc[p] * sc[s])) for (p, s), k in j.items())
    return tot, cells
obs, cobs = cmi(strata); rng = random.Random(0); null = []; acc = Counter()
for _ in range(2000):
    sh = {}
    for c, v in strata.items():
        ss = [s for _, s in v]; rng.shuffle(ss); sh[c] = [(p, s) for (p, _), s in zip(v, ss)]
    m, cells = cmi(sh); null.append(m); acc.update(cells)
exp = {k: v / 2000 for k, v in acc.items()}
for k in cobs: exp.setdefault(k, 0.0)
resid = sorted(((cobs[k] - e) / math.sqrt(e), k, cobs[k], round(e, 1)) for k, e in exp.items() if e >= 5)
mu = float(np.mean(null))
res = dict(words=len(rows), in_strata=N, cores=len(strata), cmi=obs, null_mean=mu, excess=obs - mu, p=(sum(x >= obs for x in null) + 1) / 2001,
           constrains=bool((sum(x >= obs for x in null) + 1) / 2001 < 0.01),
           top_cells=[dict(prefix=k[0], suffix=k[1], obs=o, exp=e, z=round(z, 1)) for z, k, o, e in resid[-10:][::-1]],
           structural_zeros=[dict(prefix=k[0], suffix=k[1], exp=e) for z, k, o, e in resid if o == 0])
print(json.dumps(res, indent=1)); json.dump(res, open(R / ("reports/prefix_suffix_bydialect.json" if BYDIA else "reports/prefix_suffix.json"), "w"), indent=1, default=str)
