"""Pre-registered cross-validated replication of line_vs_page_cache.py (NOTES.md). The descriptive BOTH arm is omitted
(grid too costly over 7 folds). -> data/out_line_vs_page_cv.json"""
import sys, json, pathlib, math, zlib
import numpy as np
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
from word_start_classes import KG
from line_vs_page_cache import bits, LG, T
from vms.ivtff import parse
def vms_named(lang):
    pages = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
        if l.props.get("L") != lang: continue
        pages.setdefault(l.page, []).append(list(l.words))
    return [(zlib.crc32(f.encode()) % 7, ls) for f, ls in pages.items()]
def items(corpus):
    out = []
    for pid, (fold, ls) in enumerate(corpus):
        hist = []
        for l in ls:
            for k in range(1, len(l)):
                if len(hist) >= k: out.append((fold, pid, l[k - 1], l[k], [w[0] for w in l[:k]], hist[-k:]))
            hist += [w[0] for w in l]
    return out
if __name__ == "__main__":
    lat = W.lang_lines(["pg23306.txt", "pliny_norm.txt"], 10 ** 9); ita = W.lang_lines(["pg1012.txt"], 10 ** 9)
    nB = W.total_chars(W.vms_lines("B"))
    def cut(c, n):
        out, t = [], 0
        for i, b in enumerate(c):
            if t > n: break
            out.append((i % 7, b[1])); t += sum(sum(map(len, l)) + len(l) for l in b[1])
        return out
    C = {"VMS A": vms_named("A"), "VMS B": vms_named("B"), "Latin": cut(lat, nB), "Italian": cut(ita, nB)}
    res = {}
    for name, corp in C.items():
        I = items(corp); G = {"LINE": [], "PAGE": []}; PG = []; par = {"LINE": [], "PAGE": []}
        for f in range(7):
            fv = (f + 1) % 7
            tr = [(p, a, w) for fo, p, a, w, *_ in I if fo not in (f, fv)]
            va = [x[1:] for x in I if x[0] == fv]; te = [x[1:] for x in I if x[0] == f]
            va3 = [(p, a, w) for p, a, w, *_ in va]
            beta = min((0.5, 2, 8, 32, 128), key=lambda b: sum(-math.log2(KG(tr, T, 3, b).p(a, T(w))) for _, a, w in va3))
            m = KG(tr, T, 3, beta); b0 = bits(m, te, [], [], [])
            for arm, which in (("LINE", [0]), ("PAGE", [1])):
                lg = min(LG, key=lambda x: bits(m, va, which, [x[0]], [x[1]]).sum()); par[arm].append(lg)
                G[arm].append(b0 - bits(m, te, which, [lg[0]], [lg[1]]))
            PG.append(np.array([x[0] for x in te]))
        g = {k: np.concatenate(v) for k, v in G.items()}; pg = np.concatenate(PG); dd = g["LINE"] - g["PAGE"]
        pages = np.unique(pg); idx = [np.where(pg == q)[0] for q in pages]; rng = np.random.default_rng(0)
        boots = [np.concatenate([idx[i] for i in rng.integers(0, len(pages), len(pages))]) for _ in range(300)]
        se = lambda v: float(np.std([v[b].mean() for b in boots]))
        r = dict(n=len(dd), LINE=dict(gain=float(g["LINE"].mean()), se=se(g["LINE"]), params=par["LINE"]),
                 PAGE=dict(gain=float(g["PAGE"].mean()), se=se(g["PAGE"]), params=par["PAGE"]), delta=float(dd.mean()), delta_se=se(dd))
        res[name] = r
        print(f"{name:8s} n={r['n']} LINE {r['LINE']['gain']:+.4f}±{r['LINE']['se']:.4f}  PAGE {r['PAGE']['gain']:+.4f}±{r['PAGE']['se']:.4f}  "
              f"Δ {r['delta']:+.4f}±{r['delta_se']:.4f} ({r['delta']/max(r['delta_se'],1e-9):+.1f} SE)", flush=True)
    json.dump(res, open(R / "data/out_line_vs_page_cv.json", "w"), indent=1)
