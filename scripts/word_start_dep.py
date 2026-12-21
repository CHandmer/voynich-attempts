"""Pre-registered word-start dependence test (NOTES.md). -> data/out_word_start_dep.json"""
import sys, json, pathlib, random, math
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
def pairs(corpus):
    """-> {split: [(page_id, prev, w)]}"""
    out = defaultdict(list)
    for pid, (sp, ls) in enumerate(corpus):
        for l in ls:
            for a, b in zip(l, l[1:]): out[sp].append((pid, a, b))
    return out
def null(corpus, seed):
    rng = random.Random(seed); bysuf = defaultdict(lambda: defaultdict(Counter))
    for sp, ls in corpus:
        for l in ls:
            for w in l: bysuf[sp][w[-3:]][w] += 1
    cache = {}
    def draw(sp, w):
        k = (sp, w[-3:])
        if k not in cache: c = bysuf[sp][w[-3:]]; cache[k] = (list(c), list(c.values()))
        ws, wt = cache[k]; return rng.choices(ws, weights=wt)[0]
    return [(sp, [[draw(sp, w) for w in l[:-1]] + [l[-1]] if l else l for l in ls]) for sp, ls in corpus]
class Model:
    def __init__(s, tr, T, beta, alpha):
        s.T, s.beta, s.alpha = T, beta, alpha
        s.c = [defaultdict(Counter) for _ in range(4)]; s.cw = defaultdict(Counter); s.V = Counter()
        for _, a, b in tr:
            t = T(b); s.V[t] += 1; s.cw[a][t] += 1
            for k in range(4): s.c[k][a[-k:] if k else ""][t] += 1
        s.nV = len(s.V) + 1
    def p3(s, a, t):
        p = 1.0 / s.nV
        for k in range(4):
            c = s.c[k].get(a[-k:] if k else "")
            if c: p = (c[t] + s.beta * p) / (sum(c.values()) + s.beta)
        return p
    def pw(s, a, t):
        q = s.p3(a, t); c = s.cw.get(a)
        return (c[t] + s.alpha * q) / (sum(c.values()) + s.alpha) if c else q
    def gains(s, te):
        return np.array([math.log2(s.pw(a, s.T(b))) - math.log2(s.p3(a, s.T(b))) for _, a, b in te]), np.array([p for p, _, _ in te])
def run(corpus, T):
    P = pairs(corpus)
    beta = min((0.5, 2, 8, 32), key=lambda b: -sum(math.log2(Model(P["train"], T, b, 1).p3(a, T(w))) for _, a, w in P["val"]))
    m0 = Model(P["train"], T, beta, 1)
    alpha = min((1, 4, 16, 64, 256), key=lambda al: -sum(math.log2(Model(P["train"], T, beta, al).pw(a, T(w))) for _, a, w in P["val"]))
    g, pg = Model(P["train"], T, beta, alpha).gains(P["test"])
    return g, pg, beta, alpha
TARGETS = {"T1": lambda w: w[:1], "T2": lambda w: w[:2]}
if __name__ == "__main__":
    lat = W.lang_lines(["pg23306.txt", "pliny_norm.txt"], 10 ** 9); ita = W.lang_lines(["pg1012.txt"], 10 ** 9)
    nA = W.total_chars(W.vms_lines("A")); nB = W.total_chars(W.vms_lines("B"))
    def cut(c, n):
        out, t = [], 0
        for b in c:
            if t > n: break
            out.append(b); t += sum(sum(map(len, l)) + len(l) for l in b[1])
        return out
    C = {"VMS A": W.vms_lines("A"), "VMS B": W.vms_lines("B"), "Latin": cut(lat, nB), "Italian": cut(ita, nB)}
    res = {}
    for name, corp in C.items():
        res[name] = {}
        for tn, T in TARGETS.items():
            g, pg, beta, alpha = run(corp, T); rng = np.random.default_rng(0); pages = np.unique(pg)
            boots = []
            for _ in range(200):
                sel = rng.choice(pages, len(pages)); boots.append(np.concatenate([g[pg == p] for p in sel]).mean())
            nulls = [run(null(corp, s), T)[0].mean() for s in range(3)]
            ex = g.mean() - np.mean(nulls); se = math.sqrt(np.std(boots) ** 2 + np.std(nulls, ddof=1) ** 2)
            res[name][tn] = dict(gain=float(g.mean()), gain_null=float(np.mean(nulls)), nulls=[float(x) for x in nulls], excess=float(ex), se=float(se), n=len(g), beta=beta, alpha=alpha)
            print(f"{name:8s} {tn}: gain {g.mean():+.4f}  null {np.mean(nulls):+.4f}  excess {ex:+.4f} ± {se:.4f} ({ex/se:+.1f} SE)  n={len(g)} β={beta} α={alpha}", flush=True)
    json.dump(res, open(R / "data/out_word_start_dep.json", "w"), indent=1)
