"""POST-HOC hand-rule test: does a word's first glyph echo the first glyphs of earlier words in the same line?
Base: P3(T1 | last 3 glyphs of previous word), as in word_start_dep.py (beta fitted on val).
Rule C1 (first-glyph line cache): P = (1-l)*P3 + l*Cache, Cache(t) = (#earlier words in line starting with t + g*P3(t)) / (k + g).
Rule C2 (previous-word first glyph): P = (1-l)*P3 + l*[t == first glyph of w_prev]  (a 'repeat the opener' rule).
Rule C3: both, two weights. Parameters (l, g) fitted on val by grid; scored on test, pairs with k >= 1 earlier word.
Gain = bits(P3) - bits(rule) per word start; page-bootstrap SE. Corpora: VMS A, VMS B, Latin, Italian (B-sized).
-> data/out_line_cache_rule.json"""
import sys, json, pathlib, math, itertools
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
from word_start_classes import KG
T = lambda w: w[:1]
def items(corpus):
    out = defaultdict(list)
    for pid, (sp, ls) in enumerate(corpus):
        for l in ls:
            for k in range(1, len(l)): out[sp].append((pid, l[k - 1], l[k], [w[0] for w in l[:k]]))
    return out
def probs(m, a, firsts, t, l1, g, l2):
    p3 = m.p(a, t); c = Counter(firsts)
    cache = (c[t] + g * p3) / (len(firsts) + g)
    rep = 1.0 if t == a[0] else 0.0
    return (1 - l1 - l2) * p3 + l1 * cache + l2 * rep
def bits(m, its, *par): return np.array([-math.log2(max(probs(m, a, f, T(w), *par), 1e-12)) for _, a, w, f in its])
L1 = [0, 0.05, 0.1, 0.2, 0.3, 0.45]; G = [0.5, 2, 8]; L2 = [0, 0.02, 0.05, 0.1, 0.2]
if __name__ == "__main__":
    lat = W.lang_lines(["pg23306.txt", "pliny_norm.txt"], 10 ** 9); ita = W.lang_lines(["pg1012.txt"], 10 ** 9)
    nB = W.total_chars(W.vms_lines("B"))
    def cut(c, n):
        out, t = [], 0
        for b in c:
            if t > n: break
            out.append(b); t += sum(sum(map(len, l)) + len(l) for l in b[1])
        return out
    C = {"VMS A": W.vms_lines("A"), "VMS B": W.vms_lines("B"), "Latin": cut(lat, nB), "Italian": cut(ita, nB)}
    res = {}
    for name, corp in C.items():
        I = items(corp); tr3 = [(p, a, w) for p, a, w, _ in I["train"]]; va3 = [(p, a, w) for p, a, w, _ in I["val"]]
        beta = min((0.5, 2, 8, 32, 128), key=lambda b: sum(-math.log2(KG(tr3, T, 3, b).p(a, T(w))) for _, a, w in va3))
        m = KG(tr3, T, 3, beta)
        pg = np.array([p for p, *_ in I["test"]]); pages = np.unique(pg); idx = [np.where(pg == p)[0] for p in pages]
        rng = np.random.default_rng(0); boots = [np.concatenate([idx[i] for i in rng.integers(0, len(pages), len(pages))]) for _ in range(300)]
        b0 = bits(m, I["test"], 0, 1, 0); r = dict(n=len(b0), p3_bits=float(b0.mean()))
        for rule, grid in (("C1 line cache", [(l, g, 0) for l in L1 for g in G]), ("C2 repeat opener", [(0, 1, l) for l in L2]),
                           ("C3 both", [(l, g, l2) for l in L1 for g in G for l2 in L2 if l + l2 < 0.9])):
            par = min(grid, key=lambda q: bits(m, I["val"], *q).sum())
            dd = b0 - bits(m, I["test"], *par)
            r[rule] = dict(params=par, gain=float(dd.mean()), se=float(np.std([dd[b].mean() for b in boots])))
        res[name] = r
        print(f"{name:8s} n={r['n']} P3 {r['p3_bits']:.3f}  " + "  ".join(f"{k}: {v['gain']:+.4f}±{v['se']:.4f} {v['params']}" for k, v in r.items() if isinstance(v, dict)), flush=True)
    json.dump(res, open(R / "data/out_line_cache_rule.json", "w"), indent=1)
