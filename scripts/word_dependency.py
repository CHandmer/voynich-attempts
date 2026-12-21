"""Word-to-word dependency: mutual information between consecutive words (within lines), bias-corrected by
subtracting the MI of the same token stream globally shuffled (mean of 10). Also at the level of word 'classes'
(frequency-ranked top 50 words, rest -> UNK) which is less sensitive to vocabulary size. Same token count for all."""
import sys, json, pathlib, random, math
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from vms.ivtff import parse
from vms.stats import strip_gutenberg, normalize_text
N = 30000
def mi(pairs):
    c = Counter(pairs); n = sum(c.values()); a = Counter(); b = Counter()
    for (x, y), v in c.items(): a[x] += v; b[y] += v
    return sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in c.items())
def lines_to_pairs(lines, f=lambda w: w):
    return [(f(x), f(y)) for l in lines for x, y in zip(l, l[1:])]
def analyse(lines):
    toks = [w for l in lines for w in l]; out = {}
    top = {w for w, _ in Counter(toks).most_common(50)}
    for name, f in [("word", lambda w: w), ("top50", lambda w: w if w in top else "UNK"), ("last_glyph->first_glyph", None)]:
        if f is None:
            pairs = [(x[-1], y[0]) for l in lines for x, y in zip(l, l[1:])]
        else:
            pairs = lines_to_pairs(lines, f)
        real = mi(pairs); sh = []
        rng = random.Random(0)
        for _ in range(10):
            t = toks[:]; rng.shuffle(t); it = iter(t); sl = [[next(it) for _ in l] for l in lines]
            sh.append(mi([(x[-1], y[0]) for l in sl for x, y in zip(l, l[1:])] if f is None else lines_to_pairs(sl, f)))
        out[name] = dict(mi=real, shuffled=float(np.mean(sh)), excess=real - float(np.mean(sh)))
    return out
def cut(lines):
    out, n = [], 0
    for l in lines:
        if n >= N: break
        out.append(l); n += len(l)
    return out
L = parse(R / "data/raw/ZL3b-n.txt")
texts = {"VMS all": cut([[w for w in l.words if "?" not in w] for l in L if l.ltype.startswith("P")]),
         "VMS B": cut([[w for w in l.words if "?" not in w] for l in L if l.ltype.startswith("P") and l.props.get("L") == "B"])}
for k, f in [("Latin Descartes", "pg23306.txt"), ("Italian Dante", "pg1012.txt"), ("Spanish Quijote", "pg2000.txt"), ("German Faust", "pg2229.txt"), ("English KJV", "pg10.txt")]:
    t = strip_gutenberg(open(R / "data/corpora" / f, encoding="utf-8", errors="ignore").read())
    texts[k] = cut([x for x in (normalize_text(y) for y in t.split("\n")) if x])
res = {}
for k, ls in texts.items():
    r = analyse(ls); res[k] = r
    print(f"{k:16s} tokens={sum(map(len, ls)):6d} " + "  ".join(f"{n}: {v['mi']:.3f}-{v['shuffled']:.3f}={v['excess']:.3f}" for n, v in r.items()))
json.dump(res, open(R / "data/out_word_dependency.json", "w"), indent=1)
