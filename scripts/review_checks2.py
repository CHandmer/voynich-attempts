"""POST-HOC checks after review (2026-11-18):
1. Dilution control for C_nopara: freeze the same number of random non-paragraph-first lines per page.
2. Drift profile with the MI null shuffled within page (removes page mix), word + first glyph, VMS / A / B, para-first blanked.
3. Same profile on the G9 corpus.  -> data/out_review_checks2.json"""
import sys, json, pathlib, random, math
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shuffle_c_variants as SV, word_order_test as W, line_cooccurrence as LC, shootout as S
import g9_model as G9
out = {}
def mi(p):
    c = Counter(p); n = sum(c.values()); a, b = Counter(), Counter()
    for (x, y), v in c.items(): a[x] += v; b[y] += v
    return sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in c.items())
def profile(pages, rng, feats=("first", "word"), cap=40000):
    LC.TOP = {w for w, _ in Counter(w for ls in pages.values() for l in ls for w in l).most_common(100)}
    pp = LC.pairs_by_page(pages); keys = [k for k in pp if pp[k]["0"] and pp[k]["1"]]
    def one(ks, r):
        res = {}
        for c in LC.CLASSES:
            tagged = [(k, q) for k in ks for q in pp[k][c]]
            n = min(cap, *(sum(len(pp[k][cc]) for k in ks) for cc in LC.CLASSES))
            if len(tagged) > n: tagged = r.sample(tagged, n)
            for f in feats:
                fn = LC.FEATS[f]; xs = [(k, fn(x)) for k, (x, _) in tagged]; ys = [fn(y) for _, (_, y) in tagged]
                real = mi([(x, y) for (_, x), y in zip(xs, ys)])
                # null: shuffle y within page
                byp = {}
                for i, (k, _) in enumerate(xs): byp.setdefault(k, []).append(i)
                nulls = []
                for _ in range(3):
                    y2 = ys[:]
                    for idx in byp.values():
                        v = [ys[i] for i in idx]; r.shuffle(v)
                        for i, z in zip(idx, v): y2[i] = z
                    nulls.append(mi([(x, y) for (_, x), y in zip(xs, y2)]))
                res.setdefault(f, {})[c] = real - float(np.mean(nulls))
        return res
    base = one(keys, rng); bs = [one([rng.choice(keys) for _ in keys], random.Random(b)) for b in range(60)]
    o = {}
    for f in feats:
        o[f] = dict(M=base[f], d01=base[f]["0"] - base[f]["1"], se01=float(np.std([b[f]["0"] - b[f]["1"] for b in bs])),
                    d1far=base[f]["1"] - base[f]["far"], se1far=float(np.std([b[f]["1"] - b[f]["far"] for b in bs])))
    return o
if __name__ == "__main__":
    # 1 dilution control
    prev = json.load(open(R / "data/out_word_order.json"))["VMS"]; o = np.array([x["tf_bits_per_word"] for x in prev["orig"]])
    def c_randfreeze(seed):
        rng = random.Random(seed); res = []
        for f, ls in SV.pages.items():
            nl = [list(w) for w, _ in ls]; npara = sum(p for _, p in ls)
            nonp = [i for i, (_, p) in enumerate(ls) if not p]; frozen = set(rng.sample(nonp, min(npara, len(nonp))))
            SV.swap_slots(nl, [i for i in range(len(ls)) if i not in frozen and not (ls[i][1] and False)] if False else
                          [i for i in range(len(ls)) if i not in frozen], rng)
            res.append((SV.sp(f), nl))
        return res
    sh = np.array([W.score(c_randfreeze(400 + s), s)["tf_bits_per_word"] for s in range(3)])
    out["C_randfreeze"] = dict(D=float(sh.mean() - o.mean()), sigma=float(math.sqrt(o.std(ddof=1) ** 2 + sh.std(ddof=1) ** 2)))
    print("C_randfreeze", out["C_randfreeze"], flush=True)
    # 2 drift profile, para-first blanked
    pages = {f: [[] if p else w for w, p in ls] for f, ls in SV.pages.items()}
    for name, sel in (("VMS", None), ("VMS A", "A"), ("VMS B", "B")):
        pg = {k: v for k, v in pages.items() if sel is None or S.LANG.get(k) == sel}
        out[name] = profile(pg, random.Random(0)); print(name, json.dumps(out[name]), flush=True)
    # 3 G9 corpus, para-first blanked the same way
    corp = G9.gen(0); g9p = {}
    for (spl, ls), (f, orig) in zip(corp, SV.pages.items()): g9p[f] = [[] if p else w for w, (_, p) in zip(ls, orig)]
    out["G9"] = profile(g9p, random.Random(0)); print("G9", json.dumps(out["G9"]), flush=True)
    json.dump(out, open(R / "data/out_review_checks2.json", "w"), indent=1)
