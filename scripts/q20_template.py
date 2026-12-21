"""Pre-registered 2026-12-16 (NOTES): progress-within-paragraph structure in the stars section (quire T). Train folios, ZL external."""
import sys, json, math, random, pathlib
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R)]
from vms.ivtff import parse
from vms.streams import _sp
split0 = json.load(open(R / "data/ocr/split/folio_split.json"))
L = [l for l in parse(R / "data/raw/ZL3b-n.txt") if l.words and l.ltype.startswith("P") and l.props.get("Q") == "T" and l.props.get("I") == "S" and _sp(l.page, split0) == "train"]
paras, cur, pg = [], None, None
for l in L:
    if l.para_start or l.page != pg:
        if cur: paras.append(cur)
        cur = []; pg = l.page
    cur.append(l.words)
if cur: paras.append(cur)
paras = [p for p in paras if len(p) >= 3]
items = []   # per paragraph: list of (bin, word)
for p in paras:
    n = sum(len(ws) for ws in p); k = 0; it = []
    for li, ws in enumerate(p):
        for wi, w in enumerate(ws):
            if li > 0 and 0 < wi < len(ws) - 1 and "?" not in w and "*" not in w: it.append((min(4, int(5 * k / n)), w))
            k += 1
    if it: items.append(it)
wc = Counter(w for it in items for _, w in it); top = {w for w, _ in wc.most_common(50)}
def mi(items):
    c = Counter((b, w if w in top else "OTHER") for it in items for b, w in it); N = sum(c.values())
    cb = Counter(); cw = Counter()
    for (b, w), v in c.items(): cb[b] += v; cw[w] += v
    return sum(v / N * math.log2(v * N / (cb[b] * cw[w])) for (b, w), v in c.items()), c
def lenrho(items):
    b = np.array([x for it in items for x, _ in it], float); l = np.array([len(w) for it in items for _, w in it], float)
    rb = b.argsort().argsort(); rl = l.argsort().argsort(); return float(np.corrcoef(rb, rl)[0, 1])
obs, cobs = mi(items); obs_l = lenrho(items); rng = random.Random(0); null = []; null_l = []; acc = Counter()
for _ in range(2000):
    sh = []
    for it in items:
        ws = [w for _, w in it]; rng.shuffle(ws); sh.append([(b, w) for (b, _), w in zip(it, ws)])
    m, c = mi(sh); null.append(m); null_l.append(lenrho(sh)); acc.update(c)
mu = float(np.mean(null)); sd = float(np.std(null))
exp = {k: v / 2000 for k, v in acc.items()}
resid = sorted(((cobs[k] - exp[k]) / math.sqrt(exp[k]), k, cobs[k], round(exp[k], 1)) for k in exp if exp[k] >= 5)
res = dict(paragraphs=len(paras), eligible_words=sum(len(it) for it in items), mi=obs, null_mean=mu, null_sd=sd, z=(obs - mu) / sd, p=(sum(x >= obs for x in null) + 1) / 2001,
           template=bool((sum(x >= obs for x in null) + 1) / 2001 < 0.01),
           len_rho=obs_l, len_null_mean=float(np.mean(null_l)), len_p_two=(sum(abs(x - np.mean(null_l)) >= abs(obs_l - np.mean(null_l)) for x in null_l) + 1) / 2001,
           top_excess=[dict(bin=k[0], word=k[1], obs=o, exp=e, z=round(z, 2)) for z, k, o, e in resid[-10:][::-1]],
           top_deficit=[dict(bin=k[0], word=k[1], obs=o, exp=e, z=round(z, 2)) for z, k, o, e in resid[:6]])
print(json.dumps(res, indent=1)); json.dump(res, open(R / "reports/q20_template.json", "w"), indent=1)
