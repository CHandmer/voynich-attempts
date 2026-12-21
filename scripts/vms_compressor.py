"""Voynich compressor v1 (Casey's yardstick): held-out bits per page for whole words.
P(w) = mixture of: S glyph model (Witten-Bell order-5 over glyph units, proper over all strings), A global word unigram backed by S, B page cache backed by A,
C copy from the last K words on the page (exact, or uniform over that source's attested 1-edit neighbours). Weights and e0 by EM on validation pages.
-> data/out_vms_compressor.json"""
import sys, json, math, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from genre_wordorder import OWN
import merge_controls as MC
UN = ["cth", "ckh", "cph", "cfh", "ch", "sh", "q", "o", "a", "i", "n", "r", "l", "s", "d", "y", "e", "k", "t", "p", "f", "m", "g", "x"]
def units(w):
    out, i = [], 0
    while i < len(w):
        for u in UN:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return out
class WB:
    def __init__(self, words, order=5):
        self.o = order; self.C = collections.defaultdict(collections.Counter); self.A = set()
        for w in words:
            s = ["<w>"] * (order - 1) + units(w) + ["</w>"]
            for i in range(order - 1, len(s)):
                self.A.add(s[i])
                for n in range(order): self.C[tuple(s[i - n:i])][s[i]] += 1
        self.V = len(self.A) + 1; self.cache = {}
    def p(self, h, c):
        pr = 1 / self.V
        for n in range(0, self.o):
            t = self.C.get(tuple(h[len(h) - n:]) if n else ())
            if not t: break
            N = sum(t.values()); T = len(t); pr = (t[c] + T * pr) / (N + T)
        return pr
    def logp(self, w):
        if w in self.cache: return self.cache[w]
        s = ["<w>"] * (self.o - 1) + units(w) + ["</w>"]; lp = sum(math.log2(self.p(s[i - self.o + 1:i], s[i])) for i in range(self.o - 1, len(s))); self.cache[w] = lp; return lp
def components(pages, keys, S, A_cnt, Ntok, K, vocab, nb):
    beta = 50.0; alpha = 10.0; out = []
    for k in keys:
        hist = []; cache = collections.Counter()
        for l in pages[k]:
            for w in l:
                pS = 2 ** S.logp(w); pA = (A_cnt.get(w, 0) + beta * pS) / (Ntok + beta)
                pB = (cache[w] + alpha * pA) / (sum(cache.values()) + alpha)
                src = hist[-K:]; ex = ne = 0.0; fall = 0.0
                for s in src:
                    ex += (w == s) / len(src) if src else 0
                    N1 = nb.get(s)
                    if N1: ne += (w in N1) / len(N1) / len(src)
                    else: fall += 1 / len(src)
                out.append((pS, pA, pB, ex, ne, fall, bool(src)))
                hist.append(w); cache[w] += 1
    return out
def mix(comp, w, e0):
    lp = []
    for pS, pA, pB, ex, ne, fall, has in comp:
        pC = (e0 * ex + (1 - e0) * ne + fall * pA) if has else pA
        lp.append(math.log2(w[0] * pS + w[1] * pA + w[2] * pB + w[3] * pC))
    return np.array(lp)
def em(comp, it=80):
    w = np.ones(4) / 4; e0 = 0.5
    for _ in range(it):
        best = None
        for e in np.linspace(0.05, 0.95, 19):
            M = np.array([[pS, pA, pB, (e * ex + (1 - e) * ne + fall * pA) if has else pA] for pS, pA, pB, ex, ne, fall, has in comp]).T
            r = w[:, None] * M; ll = np.log2(r.sum(0)).sum()
            if best is None or ll > best[0]: best = (ll, e, r / r.sum(0))
        _, e0, resp = best; w2 = resp.mean(1)
        if np.abs(w2 - w).max() < 1e-4: w = w2; break
        w = w2
    return w, e0
if __name__ == "__main__":
    keys = sorted(OWN); test = [k for k in keys[::5]]; trk = [k for k in keys if k not in set(test)]; val = trk[::4]; tr = [k for k in trk if k not in set(val)]
    OUT = {}
    for K in (5, 20, 60):
        def train(ks):
            toks = [w for k in ks for l in OWN[k] for w in l]; S = WB(toks); A = collections.Counter(toks); vocab = set(A); al = sorted({u for w in vocab for u in units(w)})
            nb = {}
            return S, A, len(toks), vocab, nb
        S, A, N, vocab, nb = train(tr)
        allw = {w for k in keys for l in OWN[k] for w in l}
        nb = {s: [x for x in MC.neighbours1(s, vocab, sorted(set("".join(vocab)))) ] for s in allw}
        nb = {s: set(v) for s, v in nb.items() if v}
        cv = components(OWN, val, S, A, N, K, vocab, nb); w, e0 = em(cv)
        S, A, N, vocab, _ = train(trk); nb = {s: set(MC.neighbours1(s, vocab, sorted(set("".join(vocab))))) for s in allw}; nb = {s: v for s, v in nb.items() if v}
        ct = components(OWN, test, S, A, N, K, vocab, nb)
        lp = mix(ct, w, e0); bpw = -lp.mean(); wpp = np.mean([sum(map(len, OWN[k])) for k in test])
        only = {nm: -np.log2(np.array([c[i] for c in ct])).mean() for i, nm in ((0, "S glyph model only"), (1, "A global unigram only"), (2, "B page cache only"))}
        OUT[K] = dict(weights=dict(zip(["S", "A", "B", "C"], map(float, w))), e0=float(e0), bits_per_word=float(bpw), bits_per_page=float(bpw * wpp), only=only)
        print(f"K={K:3d}: mixture {bpw:.2f} bits/word = {bpw * wpp:.0f} bits/page | weights S {w[0]:.2f} A {w[1]:.2f} B {w[2]:.2f} C(copy) {w[3]:.2f}, exact-copy share e0 {e0:.2f} | "
              + ", ".join(f"{k} {v:.2f}" for k, v in only.items()), flush=True)
    json.dump(OUT, open(D / "out_vms_compressor.json", "w"), indent=1, default=float)
