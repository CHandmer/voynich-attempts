"""EXPLORATORY (Casey: Wilkins-style philosophical language, similar words for similar subjects). Two predictions:
(1) word STARTS carry the topic: MI(page ; first k glyphs) > MI(page ; last k glyphs), shuffle-corrected
    (words permuted across pages, 5 reps), k = 1, 2; normalised by H(feature).
(2) dense vocabulary: share of word types (freq >= 2) with another type at edit distance 1; languages at equal type count.
Pages: VMS folios (A, B separately); languages: 1500-char blocks. -> data/out_philosophical.json"""
import sys, json, pathlib, math, random
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
from raw_stats import merge_units, UNITS
def H(c):
    n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values())
def mi(pairs):
    return H(Counter(p for p, _ in pairs)) + H(Counter(f for _, f in pairs)) - H(Counter(pairs))
def page_mi(pages, f, reps=5):
    pairs = [(i, f(w)) for i, ws in enumerate(pages) for w in ws]; real = mi(pairs)
    rng = random.Random(0); feats = [x for _, x in pairs]; nulls = []
    for _ in range(reps):
        rng.shuffle(feats); nulls.append(mi([(p, x) for (p, _), x in zip(pairs, feats)]))
    hf = H(Counter(x for _, x in pairs)); return (real - np.mean(nulls)) / hf
def density(words, ntypes):
    c = Counter(words); types = [w for w, n in c.most_common() if n >= 2][:ntypes]; S = set(types)
    al = set("".join(types)); hit = 0
    for w in types:
        found = False
        for i in range(len(w) + 1):
            for a in al:
                if w[:i] + a + w[i:] in S: found = True; break                     # insertion
                if i < len(w) and a != w[i] and w[:i] + a + w[i + 1:] in S: found = True; break   # substitution
            if not found and i < len(w) and len(w) > 1 and w[:i] + w[i + 1:] in S: found = True  # deletion
            if found: break
        hit += found
    return hit / len(types), len(types)
if __name__ == "__main__":
    inv = {chr(0x100 + k): u for k, u in enumerate(UNITS)}
    C = {}
    for lang in ("A", "B"):
        C[f"VMS {lang}"] = [[w for l in ls for w in l] for _, ls in W.vms_lines(lang)]
        C[f"VMS {lang} (units)"] = [[merge_units(w) for w in p] for p in C[f"VMS {lang}"]]
    nB = sum(map(len, C["VMS B"]))
    for name, fs in (("Latin", ["pg23306.txt", "pliny_norm.txt"]), ("Italian", ["pg1012.txt"]), ("Spanish", ["pg2000.txt"]), ("German", ["pg2229.txt"]), ("English", ["pg10.txt"])):
        pages, n = [], 0
        for _, ls in W.lang_lines(fs, 10 ** 9):
            ws = [w for l in ls for w in l]; pages.append(ws); n += len(ws)
            if n >= nB: break
        C[name] = pages
    res = {}; NT = 1500
    for name, pages in C.items():
        r = {}
        for k in (1, 2):
            s = page_mi(pages, lambda w: w[:k]); e = page_mi(pages, lambda w: w[-k:])
            r[f"start{k}"] = float(s); r[f"end{k}"] = float(e); r[f"ratio{k}"] = float(s / e) if e > 0 else None
        r["density"], r["ntypes"] = density([w for p in pages for w in p], NT)
        res[name] = r
        print(f"{name:16s} pages {len(pages):4d}  topic-MI start1 {r['start1']:.4f} end1 {r['end1']:.4f} (ratio {r['ratio1'] or float('nan'):.2f})  "
              f"start2 {r['start2']:.4f} end2 {r['end2']:.4f} (ratio {r['ratio2'] or float('nan'):.2f})  | 1-edit neighbour share {r['density']:.2f} of {r['ntypes']} types", flush=True)
    json.dump(res, open(R / "data/out_philosophical.json", "w"), indent=1)
