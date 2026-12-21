"""POST-HOC follow-up to the word-start dependence test. Same pairs/targets/splits as word_start_dep.py.
Bits per word start (T1, T2) for: P0 (no context), P1/P2/P3/P4 (last k glyphs of the previous word), and
P3 + a coarse class of the whole previous word (first glyph; length bin; gallows yes/no; all three), backing off to P3.
-> data/out_word_start_classes.json"""
import sys, json, pathlib, math
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
from word_start_dep import pairs, TARGETS
GAL = set("ktpf")
CLS = {"first": lambda w: w[0], "lenbin": lambda w: min(len(w), 7), "gallows": lambda w: bool(GAL & set(w)),
       "first+len+gal": lambda w: (w[0], min(len(w), 7), bool(GAL & set(w))), "word": lambda w: w}
class KG:
    """hierarchical Dirichlet backoff over the last k glyphs of the previous word, k = 0..K"""
    def __init__(s, tr, T, K, beta):
        s.K, s.beta, s.T = K, beta, T; s.c = [defaultdict(Counter) for _ in range(K + 1)]; V = set()
        for _, a, b in tr:
            t = T(b); V.add(t)
            for k in range(K + 1): s.c[k][a[-k:] if k else ""][t] += 1
        s.n = {k: {h: sum(c.values()) for h, c in s.c[k].items()} for k in range(K + 1)}; s.nV = len(V) + 1
    def p(s, a, t):
        q = 1.0 / s.nV
        for k in range(s.K + 1):
            h = a[-k:] if k else ""; c = s.c[k].get(h)
            if c: q = (c[t] + s.beta * q) / (s.n[k][h] + s.beta)
        return q
class Cls:
    def __init__(s, tr, T, base, f, alpha):
        s.base, s.f, s.alpha, s.T = base, f, alpha, T; s.c = defaultdict(Counter)
        for _, a, b in tr: s.c[(a[-3:], f(a))][T(b)] += 1
    def p(s, a, t):
        q = s.base.p(a, t); c = s.c.get((a[-3:], s.f(a)))
        return (c[t] + s.alpha * q) / (sum(c.values()) + s.alpha) if c else q
def bits(m, te, T): return np.array([-math.log2(m.p(a, T(b))) for _, a, b in te])
def best(make, grid, va, T): return min(grid, key=lambda g: bits(make(g), va, T).sum())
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
        P = pairs(corp); tr, va, te = P["train"], P["val"], P["test"]; pg = np.array([p for p, _, _ in te]); pages = np.unique(pg)
        res[name] = {}
        for tn, T in TARGETS.items():
            r = {}; vecs = {}
            for K in range(5):
                b = best(lambda g: KG(tr, T, K, g), (0.5, 2, 8, 32, 128), va, T); vecs[f"P{K}"] = bits(KG(tr, T, K, b), te, T)
            b3 = best(lambda g: KG(tr, T, 3, g), (0.5, 2, 8, 32, 128), va, T); base = KG(tr, T, 3, b3)
            for cn, f in CLS.items():
                al = best(lambda g: Cls(tr, T, base, f, g), (1, 4, 16, 64, 256, 1024), va, T); vecs["P3+" + cn] = bits(Cls(tr, T, base, f, al), te, T)
            rng = np.random.default_rng(0); idx = [np.where(pg == p)[0] for p in pages]
            boots = [np.concatenate([idx[i] for i in rng.integers(0, len(pages), len(pages))]) for _ in range(200)]
            for k, v in vecs.items():
                d = vecs["P3"] - v   # positive = better than P3
                r[k] = dict(bits=float(v.mean()), gain_vs_P3=float(d.mean()), se=float(np.std([d[s].mean() for s in boots])))
            res[name][tn] = r
            print(f"{name:8s} {tn} n={len(te)} " + "  ".join(f"{k}:{x['bits']:.3f}({x['gain_vs_P3']:+.4f}±{x['se']:.4f})" for k, x in r.items()), flush=True)
    json.dump(res, open(R / "data/out_word_start_classes.json", "w"), indent=1)
