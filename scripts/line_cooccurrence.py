"""Pre-registered line-unit co-occurrence test (NOTES.md). -> data/out_line_cooccurrence.json"""
import sys, json, pathlib, random, math
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shootout as S, minimal_model_v3 as M3, word_order_test as W
units = S.units
def gal(w):
    for c in w:
        if c in "ktpf": return c
    return "-"
TOP = None
FEATS = {"first": lambda w: units(w)[0], "last": lambda w: units(w)[-1], "len": lambda w: min(len(w), 8),
         "gallows": gal, "word": lambda w: w if w in TOP else "UNK"}
CLASSES = {"0": lambda k: k == 0, "1": lambda k: k == 1, "2-3": lambda k: k in (2, 3), "far": lambda k: k >= 6}
def pairs_by_page(pages):
    """returns {page: {class: [(x, y)]}} of word pairs"""
    out = {}
    for pg, ls in pages.items():
        d = {c: [] for c in CLASSES}
        for a in range(len(ls)):
            for b in range(a, len(ls)):
                k = b - a; cl = next((c for c, f in CLASSES.items() if f(k)), None)
                if cl is None: continue
                n = min(len(ls[a]), len(ls[b]))
                for i in range(n):
                    for j in range(n):
                        if abs(i - j) < 2: continue
                        if k == 0 and j < i: continue
                        d[cl].append((ls[a][i], ls[b][j]))
        out[pg] = d
    return out
def mi(p):
    c = Counter(p); n = sum(c.values()); a, b = Counter(), Counter()
    for (x, y), v in c.items(): a[x] += v; b[y] += v
    return sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in c.items())
def mi_corr(p, rng):
    xs = [x for x, _ in p]; ys = [y for _, y in p]; nl = []
    for _ in range(3): y2 = ys[:]; rng.shuffle(y2); nl.append(mi(list(zip(xs, y2))))
    return mi(p) - float(np.mean(nl))
def profile(pp, keys, rng, cap):
    res = {}
    pooled = {c: [q for k in keys for q in pp[k][c]] for c in CLASSES}
    n = min(cap, min(len(v) for v in pooled.values()))
    for f, fn in FEATS.items():
        res[f] = {}
        for c, v in pooled.items():
            smp = rng.sample(v, n) if len(v) > n else v
            res[f][c] = mi_corr([(fn(x), fn(y)) for x, y in smp], rng)
    return res, n
def run(pages, name, boots=200, cap=60000):
    global TOP
    TOP = {w for w, _ in Counter(w for ls in pages.values() for l in ls for w in l).most_common(100)}
    pp = pairs_by_page(pages); keys = [k for k in pp if all(pp[k][c] for c in ("0", "1"))]
    rng = random.Random(0); base, n = profile(pp, keys, rng, cap)
    bs = []
    for b in range(boots):
        bk = [rng.choice(keys) for _ in keys]; bs.append(profile(pp, bk, random.Random(b), cap // 4)[0])
    out = {"n_pairs": n, "pages": len(keys)}
    for f in FEATS:
        d = base[f]; dl = [x[f]["0"] - x[f]["1"] for x in bs]; dfar = [x[f]["1"] - x[f]["far"] for x in bs]
        out[f] = dict(M=d, dline=d["0"] - d["1"], se_dline=float(np.std(dl)), d1far=d["1"] - d["far"], se_d1far=float(np.std(dfar)))
    print(f"{name:10s} pages {len(keys):3d} n {n:6d}  " + "  ".join(f"{f}: M0 {out[f]['M']['0']:.4f} M1 {out[f]['M']['1']:.4f} Mfar {out[f]['M']['far']:.4f} Δline {out[f]['dline']:+.4f}±{out[f]['se_dline']:.4f}" for f in FEATS), flush=True)
    return out
if __name__ == "__main__":
    alpha = json.load(open(R / "data/out_minimal_model_v3.json"))["alpha"]
    shape = [(k, [len(l) for l in v]) for k, v in S.PAGES.items()]
    g7 = M3.gen(shape, 0, alpha=alpha, redup=0.0)
    lat = W.lang_lines(["pg23306.txt", "pliny_norm.txt"], 10 ** 9); ita = W.lang_lines(["pg1012.txt"], 10 ** 9)
    N = sum(len(l) for v in S.PAGES.values() for l in v)
    def lpages(c):
        out, n = {}, 0
        for i, (_, ls) in enumerate(c):
            if n > N: break
            out[i] = ls; n += sum(map(len, ls))
        return out
    corp = {"VMS": S.PAGES, "VMS A": {k: v for k, v in S.PAGES.items() if S.LANG[k] == "A"}, "VMS B": {k: v for k, v in S.PAGES.items() if S.LANG[k] == "B"},
            "G7": g7, "Italian": lpages(ita), "Latin": lpages(lat)}
    res = {name: run(p, name) for name, p in corp.items()}
    json.dump(res, open(R / "data/out_line_cooccurrence.json", "w"), indent=1)
