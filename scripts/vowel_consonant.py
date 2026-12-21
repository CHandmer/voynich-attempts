"""Descriptive / exploratory: can adjacency recover a vowel/consonant split? Validated on known languages first.
Methods: (1) Sukhotin's algorithm (within-word adjacency); (2) 2-way max-cut of the symmetrised within-word adjacency
matrix (fraction of adjacent pairs that cross the split), local search from 200 random starts.
Alternation score = cut fraction; null = same words with glyphs shuffled within each word (keeps word lengths and
glyph frequencies). Also: CV-pattern statistics of words under the recovered split.
-> data/out_vowel_consonant.json"""
import sys, json, pathlib, random
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
from raw_stats import merge_units, UNITS
def adj(words, syms):
    ix = {s: i for i, s in enumerate(syms)}; M = np.zeros((len(syms), len(syms)))
    for w in words:
        for a, b in zip(w, w[1:]): M[ix[a], ix[b]] += 1
    return M + M.T
def sukhotin(M, syms):
    M = M.copy(); np.fill_diagonal(M, 0); s = M.sum(1); V = set(); cand = set(range(len(syms)))
    while True:
        c = [i for i in cand if i not in V]
        if not c: break
        i = max(c, key=lambda k: s[k])
        if s[i] <= 0: break
        V.add(i); s = s - 2 * M[:, i]; cand.discard(i)
    return {syms[i] for i in V}
def maxcut(M, syms, starts=200, seed=0):
    rng = np.random.default_rng(seed); n = len(syms); W_ = M.copy(); np.fill_diagonal(W_, 0); tot = W_.sum() / 2
    best = (-1, None)
    for _ in range(starts):
        x = rng.integers(0, 2, n) * 2 - 1
        improved = True
        while improved:
            improved = False
            for i in rng.permutation(n):
                gain = x[i] * (W_[i] @ x)   # flipping i changes cut by this (>0 means better)
                if gain > 0: x[i] = -x[i]; improved = True
        cut = (W_ * (x[:, None] != x[None, :])).sum() / 2 / tot
        if cut > best[0]: best = (cut, x.copy())
    return best[0], best[1]
def analyse(words, label, true_v=None):
    c = Counter(g for w in words for g in w); syms = [s for s, n in c.most_common() if n >= 20]
    words = [w for w in words if all(g in c and c[g] >= 20 for g in w)]
    M = adj(words, syms); M_diag = M.copy(); np.fill_diagonal(M, 0)
    suk = sukhotin(M, syms); cut, x = maxcut(M, syms)
    side = {s for s, v in zip(syms, x) if v > 0}
    # orient: the side containing the Sukhotin vowel with max frequency is 'V'
    V = side if len(side & suk) >= len(suk - side) else set(syms) - side
    rng = random.Random(0); nulls = []
    for _ in range(5):
        sw = ["".join(rng.sample(list(w), len(w))) for w in words]; Mn = adj(sw, syms); np.fill_diagonal(Mn, 0); nulls.append(maxcut(Mn, syms, 50)[0])
    # self-adjacency (doubled letters) share
    dbl = sum(1 for w in words for a, b in zip(w, w[1:]) if a == b) / max(1, sum(len(w) - 1 for w in words))
    pat = Counter("".join("V" if g in V else "C" for g in w) for w in words)
    runs = Counter(); 
    for w in words:
        p = "".join("V" if g in V else "C" for g in w); k = 1
        for a, b in zip(p, p[1:]):
            if a == b and a == "C": k += 1
            else:
                if p[0] == "C" or True: pass
        import re
        for m in re.findall(r"C+", p): runs[len(m)] += 1
    vshare = sum(c[g] for g in V) / sum(c[g] for g in syms)
    r = dict(label=label, n_syms=len(syms), sukhotin=sorted(suk, key=lambda s: -c[s]), maxcut_V=sorted(V, key=lambda s: -c[s]),
             cut=float(cut), cut_null=float(np.mean(nulls)), excess=float(cut - np.mean(nulls)), vowel_share=vshare, doubled=dbl,
             top_patterns=pat.most_common(8), cons_runs={k: v / sum(runs.values()) for k, v in sorted(runs.items())})
    if true_v:
        tv = set(true_v) & set(syms)
        r["acc_sukhotin"] = sum((s in suk) == (s in tv) for s in syms) / len(syms); r["acc_maxcut"] = sum((s in V) == (s in tv) for s in syms) / len(syms)
    return r
if __name__ == "__main__":
    res = []
    vw = [w for _, ls in W.vms_lines() for l in ls for w in l]
    langs = (("Latin", ["pg23306.txt", "pliny_norm.txt"], "aeiouy"), ("Italian", ["pg1012.txt"], "aeiou"), ("Spanish", ["pg2000.txt"], "aeiou"),
             ("German", ["pg2229.txt"], "aeiouyäöü"), ("English", ["pg10.txt"], "aeiouy"))
    for name, fs, tv in langs:
        ws = [w for _, ls in W.lang_lines(fs, 10 ** 9) for l in ls for w in l][:len(vw)]
        res.append(analyse(ws, name, tv))
    res.append(analyse(vw, "VMS (EVA)"))
    for lang in ("A", "B"): res.append(analyse([w for _, ls in W.vms_lines(lang) for l in ls for w in l], f"VMS {lang} (EVA)"))
    inv = {chr(0x100 + k): u for k, u in enumerate(UNITS)}
    mu = [[inv.get(ch, ch) for ch in merge_units(w)] for w in vw]
    res.append(analyse([tuple(x) for x in mu], "VMS (units: ch sh cth.. iin qo as single)"))
    json.dump(res, open(R / "data/out_vowel_consonant.json", "w"), indent=1, default=str)
    for r in res:
        print(f"== {r['label']}: {r['n_syms']} symbols; cut {r['cut']:.3f} vs shuffled {r['cut_null']:.3f} (excess {r['excess']:+.3f}); V share {r['vowel_share']:.2f}; doubled {r['doubled']:.3f}"
              + (f"; accuracy Sukhotin {r['acc_sukhotin']:.2f} max-cut {r['acc_maxcut']:.2f}" if "acc_maxcut" in r else ""))
        print("   Sukhotin V:", " ".join(map(str, r["sukhotin"])), "| max-cut V:", " ".join(map(str, r["maxcut_V"])))
        print("   patterns:", " ".join(f"{p}:{n}" for p, n in r["top_patterns"]), "| C-run lengths:", {k: round(v, 3) for k, v in r["cons_runs"].items()})
