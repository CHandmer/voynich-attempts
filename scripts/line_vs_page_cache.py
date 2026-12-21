"""Pre-registered (NOTES.md): is the first-glyph echo line-local? LINE vs size-matched PAGE cache.
-> data/out_line_vs_page_cache.json"""
import sys, json, pathlib, math
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
from word_start_classes import KG
T = lambda w: w[:1]
def items(corpus):
    """(page, prev word, word, line cache firsts, page cache firsts) for words with k>=1 earlier words in line and
    >= k words on earlier lines of the page"""
    out = defaultdict(list)
    for pid, (sp, ls) in enumerate(corpus):
        hist = []
        for l in ls:
            for k in range(1, len(l)):
                if len(hist) >= k: out[sp].append((pid, l[k - 1], l[k], [w[0] for w in l[:k]], hist[-k:]))
            hist += [w[0] for w in l]
    return out
def p(m, a, t, caches, lams, gs):
    p3 = m.p(a, t); q = (1 - sum(lams)) * p3
    for c, l, g in zip(caches, lams, gs):
        if l: q += l * (Counter(c)[t] + g * p3) / (len(c) + g)
    return q
def bits(m, its, which, lams, gs):
    return np.array([-math.log2(p(m, a, T(w), [[lc, pc][i] for i in which], lams, gs)) for _, a, w, lc, pc in its])
LG = [(l, g) for l in (0, 0.05, 0.1, 0.2, 0.3, 0.45) for g in (0.5, 2, 8)]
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
        I = items(corp); tr3 = [(q, a, w) for q, a, w, *_ in I["train"]]; va3 = [(q, a, w) for q, a, w, *_ in I["val"]]
        beta = min((0.5, 2, 8, 32, 128), key=lambda b: sum(-math.log2(KG(tr3, T, 3, b).p(a, T(w))) for _, a, w in va3))
        m = KG(tr3, T, 3, beta)
        pg = np.array([x[0] for x in I["test"]]); pages = np.unique(pg); idx = [np.where(pg == q)[0] for q in pages]
        rng = np.random.default_rng(0); boots = [np.concatenate([idx[i] for i in rng.integers(0, len(pages), len(pages))]) for _ in range(300)]
        b0 = bits(m, I["test"], [], [], []); r = dict(n=len(b0)); g = {}
        for arm, which in (("LINE", [0]), ("PAGE", [1])):
            lg = min(LG, key=lambda x: bits(m, I["val"], which, [x[0]], [x[1]]).sum())
            g[arm] = b0 - bits(m, I["test"], which, [lg[0]], [lg[1]]); r[arm] = dict(params=lg, gain=float(g[arm].mean()), se=float(np.std([g[arm][b].mean() for b in boots])))
        both = min(((a, b) for a in LG for b in LG if a[0] + b[0] < 0.9), key=lambda x: bits(m, I["val"], [0, 1], [x[0][0], x[1][0]], [x[0][1], x[1][1]]).sum())
        gb = b0 - bits(m, I["test"], [0, 1], [both[0][0], both[1][0]], [both[0][1], both[1][1]])
        r["BOTH"] = dict(params=both, gain=float(gb.mean()), se=float(np.std([gb[b].mean() for b in boots])))
        dd = g["LINE"] - g["PAGE"]; r["delta"] = float(dd.mean()); r["delta_se"] = float(np.std([dd[b].mean() for b in boots]))
        res[name] = r
        print(f"{name:8s} n={r['n']} LINE {r['LINE']['gain']:+.4f}±{r['LINE']['se']:.4f} {r['LINE']['params']}  PAGE {r['PAGE']['gain']:+.4f}±{r['PAGE']['se']:.4f} {r['PAGE']['params']}  "
              f"Δ {r['delta']:+.4f}±{r['delta_se']:.4f} ({r['delta']/max(r['delta_se'],1e-9):+.1f} SE)  BOTH {r['BOTH']['gain']:+.4f}±{r['BOTH']['se']:.4f}", flush=True)
    json.dump(res, open(R / "data/out_line_vs_page_cache.json", "w"), indent=1)
