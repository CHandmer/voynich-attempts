"""Pre-registered 2026-11-22 (NOTES): context-weighted coder CW. Online from empty; every expert is conditioned on the word's
slot (line-first / interior quintile / line-last) and the previous word's last character; exact normalisation everywhere;
sampler == coder. -> data/out_cw_coder.json"""
import sys, json, math, pathlib, random, copy, time
from collections import Counter, defaultdict
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery, NAMES
from minimal_model import slot as _slot
ORDER = 5; TERM = " "; L2 = math.log2
SLOTS = ["F", "q0", "q1", "q2", "q3", "q4", "L"]
def slot(i, n): return "F" if n == 1 else _slot(i, n)
def pclass(s): return "F" if s == "F" else "L" if s == "L" else "M"

class CharWB:
    def __init__(self, alphabet):
        self.A = sorted(set(alphabet)) + [TERM]; self.c = defaultdict(Counter); self.n = Counter(); self.hist = "\f"
    def dist(self, h):
        p = np.full(len(self.A), 1 / len(self.A))
        for k in range(0, ORDER + 1):
            if k > len(h): break
            ctx = h[len(h) - k:]; n = self.n[ctx]
            if not n: break
            cc = self.c[ctx]; T = len(cc); v = np.array([cc.get(a, 0) for a in self.A], float)
            p = (v + T * p) / (n + T)
        return p
    def dist0(self, h, first):
        p = self.dist(h)
        if first: p = p.copy(); p[-1] = 0; p /= p.sum()   # no empty words: the terminator cannot come first
        return p
    def logp(self, w):
        h = self.hist; lp = 0.0; ix = {a: i for i, a in enumerate(self.A)}
        for j, ch in enumerate(w + TERM):
            lp += L2(self.dist0(h, j == 0)[ix[ch]]); h = (h + ch)[-ORDER:]
        return lp
    def sample(self, rng):
        h = self.hist; w = ""
        while True:
            p = self.dist0(h, w == ""); a = self.A[int(np.searchsorted(np.cumsum(p), rng.random() * p.sum()))]
            if a == TERM: return w
            w += a; h = (h + a)[-ORDER:]
    def update(self, w):
        h = self.hist
        for ch in w + TERM:
            for k in range(0, ORDER + 1):
                if k > len(h): break
                ctx = h[len(h) - k:]; self.c[ctx][ch] += 1; self.n[ctx] += 1
            h = (h + ch)[-ORDER:]
        self.hist = h
    def mark(self, m): self.hist = (self.hist + m)[-ORDER:]

class Cache:
    def __init__(self, nA):
        self.c = Counter(); self.C = np.zeros((nA, nA)); self.cell = defaultdict(list); self.N = 0; self.types = []
    def add(self, w, a, b):
        if w not in self.c: self.types.append(w)
        self.c[w] += 1; self.C[a, b] += 1; self.cell[(a, b)].append(w); self.N += 1

EXPERTS = ["char", "global", "page", "bigram", "pvar", "gvar"]
class CW:
    def __init__(self, alphabet):
        self.cm = CharWB(alphabet); self.L = sorted(set(alphabet)); self.ix = {a: i for i, a in enumerate(self.L)}; nA = len(self.L)
        self.nA = nA; self.G = Cache(nA); self.P = Cache(nA); self.bi = defaultdict(list); self.bic = defaultdict(Counter)
        self.F1 = defaultdict(lambda: np.zeros(nA)); self.F0 = defaultdict(lambda: np.zeros(nA)); self.Ls = defaultdict(lambda: np.zeros(nA))
        self.T = defaultdict(lambda: np.zeros(nA)); self.Tu = np.zeros(nA); self.op = np.ones(3)  # sub, ins, del
        self.alpha = {pc: {e: 1.0 for e in EXPERTS} for pc in "FML"}; self.bits = []; self.chars = []
    # ---------------- context tables
    def phi(self, s, p):
        f0 = self.F0[s]; b = (f0 + 0.5) / (f0.sum() + 0.5 * self.nA); f1 = self.F1[(s, p)]
        return (f1 + 5 * b) / (f1.sum() + 5)
    def psi(self, s): l = self.Ls[s]; return (l + 0.5) / (l.sum() + 0.5 * self.nA)
    def weights(self, cache, s, p):
        m = cache.C.sum(1) / cache.N; n = cache.C.sum(0) / cache.N
        g = np.where(m > 0, self.phi(s, p) / np.maximum(m, 1e-300), 0.0); h = np.where(n > 0, self.psi(s) / np.maximum(n, 1e-300), 0.0)
        return g, h, float(g @ cache.C @ h)
    def tri(self, l, r):
        u = (self.Tu + 0.5) / (self.Tu.sum() + 0.5 * self.nA); t = self.T[(l, r)]; return (t + 2 * u) / (t.sum() + 2)
    # ---------------- variant kernel: probability of w from u, split by op
    def opp(self, u):
        o = self.op.copy()
        if len(u) < 2: o[2] = 0
        return o / o.sum()
    def kernel(self, u, w):
        o = self.opp(u); Lu = len(u); out = np.zeros(3)
        if len(w) == Lu:
            j = next(i for i in range(Lu) if u[i] != w[i]); l = u[j - 1] if j else "^"; r = u[j + 1] if j + 1 < Lu else "$"
            t = self.tri(l, r); out[0] = o[0] / Lu * t[self.ix[w[j]]] / (1 - t[self.ix[u[j]]])
        elif len(w) == Lu + 1:
            for j in range(Lu + 1):
                if w[:j] + w[j + 1:] == u:
                    l = u[j - 1] if j else "^"; r = u[j] if j < Lu else "$"; out[1] += o[1] / (Lu + 1) * self.tri(l, r)[self.ix[w[j]]]
        elif len(w) == Lu - 1:
            for j in range(Lu):
                if u[:j] + u[j + 1:] == w: out[2] += o[2] / Lu
        return out
    def sample_edit(self, u, rng):
        o = self.opp(u); k = int(np.searchsorted(np.cumsum(o), rng.random())); Lu = len(u)
        if k == 0:
            j = rng.randrange(Lu); l = u[j - 1] if j else "^"; r = u[j + 1] if j + 1 < Lu else "$"; t = self.tri(l, r).copy(); t[self.ix[u[j]]] = 0
            a = self.L[int(np.searchsorted(np.cumsum(t), rng.random() * t.sum()))]; return u[:j] + a + u[j + 1:]
        if k == 1:
            j = rng.randrange(Lu + 1); l = u[j - 1] if j else "^"; r = u[j] if j < Lu else "$"; t = self.tri(l, r)
            a = self.L[int(np.searchsorted(np.cumsum(t), rng.random() * t.sum()))]; return u[:j] + a + u[j:]
        j = rng.randrange(Lu); return u[:j] + u[j + 1:]
    # ---------------- experts
    def experts(self, w, s, p, prev):
        e, ops = {"char": 2 ** self.cm.logp(w)}, {}
        a, b = (self.ix.get(w[0]), self.ix.get(w[-1])) if w else (None, None)
        for name, cache in (("global", self.G), ("page", self.P)):
            if not cache.N: continue
            g, h, Z = self.weights(cache, s, p)
            e[name] = cache.c[w] * g[a] * h[b] / Z if (a is not None and b is not None and cache.c[w]) else 0.0
            if name == "page":
                cands = [u for u in cache.c if abs(len(u) - len(w)) <= 1 and Levenshtein.distance(u, w, score_cutoff=1) == 1]
            else:
                cands = [u for u, d, _ in process.extract(w, cache.types, scorer=Levenshtein.distance, score_cutoff=1, limit=None) if d == 1]
            tot = np.zeros(3)
            for u in cands:
                tot += cache.c[u] * g[self.ix[u[0]]] * h[self.ix[u[-1]]] / Z * self.kernel(u, w)
            vn = "pvar" if name == "page" else "gvar"; e[vn] = float(tot.sum()); ops[vn] = tot
        if prev is not None and self.bi[prev]: e["bigram"] = self.bic[prev][w] / len(self.bi[prev])
        return e, ops
    def mix(self, pc, e):
        a = self.alpha[pc]; Z = sum(a[x] for x in e); pi = {x: a[x] / Z for x in e}; P = sum(pi[x] * e[x] for x in e)
        assert 0 < P <= 1 + 1e-9, P
        return P, pi
    def begin_word(self, s): self.cm.mark(chr(1 + SLOTS.index(s)))
    def observe(self, w, s, p, prev):
        self.begin_word(s); e, ops = self.experts(w, s, p, prev); P, pi = self.mix(pclass(s), e)
        self.bits.append(-L2(P)); self.chars.append(len(w) + 1)
        for x in pi: self.alpha[pclass(s)][x] += pi[x] * e[x] / P
        for vn, tot in ops.items():
            if tot.sum() > 0: self.op += pi[vn] * e[vn] / P * tot / tot.sum()
        self.update(w, s, p, prev)
    def update(self, w, s, p, prev):
        self.cm.update(w); a, b = self.ix[w[0]], self.ix[w[-1]]
        self.G.add(w, a, b); self.P.add(w, a, b); self.F1[(s, p)][a] += 1; self.F0[s][a] += 1; self.Ls[s][b] += 1
        x = "^" + w + "$"
        for i in range(1, len(x) - 1): self.T[(x[i - 1], x[i + 1])][self.ix[x[i]]] += 1; self.Tu[self.ix[x[i]]] += 1
        if prev is not None: self.bi[prev].append(w); self.bic[prev][w] += 1
    def sample(self, s, p, prev, rng):
        self.begin_word(s); act = ["char"] + (["global", "gvar"] if self.G.N else []) + (["page", "pvar"] if self.P.N else []) + (["bigram"] if prev is not None and self.bi[prev] else [])
        a = self.alpha[pclass(s)]; x = rng.choices(act, weights=[a[y] for y in act])[0]
        if x == "char": return self.cm.sample(rng)
        if x == "bigram": return rng.choice(self.bi[prev])
        cache = self.G if x in ("global", "gvar") else self.P; g, h, Z = self.weights(cache, s, p)
        W = cache.C * np.outer(g, h); flat = W.ravel(); k = int(np.searchsorted(np.cumsum(flat), rng.random() * flat.sum()))
        u = rng.choice(cache.cell[divmod(k, self.nA)])
        return u if x in ("global", "page") else self.sample_edit(u, rng)
    def new_page(self): self.P = Cache(self.nA); self.cm.mark("\f")
    def new_line(self): self.cm.mark("\n")
    def score_only(self, w, s, p, prev):
        """mixture probability of w at the current state without updating (for the normalisation check)."""
        h0 = self.cm.hist; self.begin_word(s); e, _ = self.experts(w, s, p, prev); self.cm.hist = h0; return self.mix(pclass(s), e)[0]

def ctx_of(line, i, n): return slot(i, n), ("^" if i == 0 else line[i - 1][-1]), (line[i - 1] if i else None)

def code_pages(c, pages):
    for pg in pages:
        c.new_page()
        for li, l in enumerate(pg):
            if li: c.new_line()
            for i, w in enumerate(l):
                s, p, prev = ctx_of(l, i, len(l)); c.observe(w, s, p, prev)

def sample_pages(c, layout, rng):
    out = []
    for pg in layout:
        c.new_page(); np_ = []
        for li, l in enumerate(pg):
            if li: c.new_line()
            line = []
            for i in range(len(l)):
                s, p, prev = ctx_of(line, i, len(l)); h0 = c.cm.hist; w = c.sample(s, p, prev, rng)
                c.cm.hist = h0; c.observe(w, s, p, prev); line.append(w)
            np_.append(line)
        out.append(np_)
    return out

def checks():
    import itertools
    rng = random.Random(3); c = CW("abc"); toy = [[["".join(rng.choices("abc", k=rng.randint(1, 3))) for _ in range(rng.randint(2, 6))] for _ in range(4)] for _ in range(4)]
    code_pages(c, toy[:3]); c.new_page(); line = []
    for l in toy[3][:1]:
        for i, w in enumerate(l[:2]): s, p, prev = ctx_of(l, i, len(l)); c.observe(w, s, p, prev); line.append(w)
    allw = ["".join(t) for k in range(1, 9) for t in itertools.product("abc", repeat=k)]
    for s, p, prev in (("q2", "a", line[-1]), ("F", "^", None), ("L", "c", "ab"), ("q0", "b", line[0]), ("q4", "a", "zz")):
        tot = sum(c.score_only(w, s, p, prev) for w in allw)
        print(f"  normalisation: sum over strings <= 8 at ({s},{p},{prev}) = {tot:.5f}", flush=True)
        assert 0.995 <= tot <= 1 + 1e-9, tot
    print("normalisation checks passed", flush=True)

def run(pages, name):
    t0 = time.time(); alph = {ch for p in pages for l in p for w in l for ch in w}; c = CW(alph); code_pages(c, pages)
    b = np.array(c.bits); ch = np.array(c.chars, float); n = len(b); half = n // 2
    o = dict(tokens=n, bits_per_word=float(b.mean()), bits_per_char=float(b.sum() / ch.sum()), second_half_bpw=float(b[half:].mean()),
             second_half_bpc=float(b[half:].sum() / ch[half:].sum()), chars_per_word=float(ch.mean()),
             tenths=[float(x.mean()) for x in np.array_split(b, 10)], weights={pc: {k: v / sum(a.values()) for k, v in a.items()} for pc, a in c.alpha.items()},
             op=(c.op / c.op.sum()).tolist())
    o["R8_second_half"] = 8 / o["second_half_bpc"]
    print(f"{name:34s} tok {n:6d} | CW {o['bits_per_word']:.2f} bits/word ({o['bits_per_char']:.3f}/char) | 2nd half {o['second_half_bpw']:.2f} | R8 2nd half {o['R8_second_half']:.2f} | tenths {' '.join(f'{x:.1f}' for x in o['tenths'])} | {time.time() - t0:.0f}s", flush=True)
    return o

def trunc(pages, N):
    out, n = [], 0
    for p in pages:
        q = []
        for l in p:
            if n >= N: break
            l = l[:N - n]; q.append(l); n += len(l)
        if q: out.append(q)
        if n >= N: break
    return out

if __name__ == "__main__":
    checks(); OUT = {}
    own = json.load(open(D / "ocr/own_transcription.json"))
    OWN = [p for p in ([[w for w in t.split() if "?" not in w] for _, t in own[sc] if [w for w in t.split() if "?" not in w]] for sc in sorted(own)) if p]
    import procedure_coder as PC, multilang_stats as M, genre_wordorder as GW, shootout as SH, gen_crosspage as GX, g13_model as G13
    OUT["VMS own (whole)"] = run(OWN, "VMS own OCR, whole text")
    json.dump(OUT, open(D / "out_cw_coder.json", "w"), indent=1)
    N = 26769; ab = json.load(open(D / "out_coder_ablate.json"))
    C = M.corpora(10 ** 9)
    LK = ["Latin (Descartes+Pliny)", "Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Italian (Dante)", "German (Faust)", "Old Czech (ces_old)"]
    ch = json.load(open(D / "out_g13.json"))["chosen"]; a_, b_, l_, v_ = map(float, ch.split(","))
    sets = {"VMS own": OWN, "ZL": list(GW.vms_zl().values())}
    for k in LK: sets[k] = PC.layout_pages([x for x in C[k] if x][:35000], OWN)
    sets["G2"] = [v for s in range(3) for v in SH.GENS["G2 self-citation"](s).values()]; sets["G2x"] = GX.G2x(0); sets["G13"] = [ls for f, spl, ls in G13.gen(0, a_, b_, l_, v_)]
    for k, v in sets.items():
        o = run(trunc(v, N), k[:34]); o["M_var_bpw_same_N"] = ab.get(k, ab.get("VMS own" if k == "VMS own" else k, {})).get("var"); OUT[k + f" (N={N})"] = o
        json.dump(OUT, open(D / "out_cw_coder.json", "w"), indent=1)
    v = OUT["VMS own (whole)"]; OUT["H_Casey"] = dict(R8=v["R8_second_half"], R_uni=3.865 / v["second_half_bpc"], verdict="10x reached" if v["R8_second_half"] >= 10 else "10x not reached")
    print("H_Casey:", OUT["H_Casey"], flush=True)
    # ---------------- H3 (Casey 2026-11-22): bits to regenerate a single page exactly
    import lzma
    src = open(__file__).read(); core = src[src.index("class CharWB"):src.index("def ctx_of")]
    prog_bits = len(lzma.compress(core.encode(), preset=9 | lzma.PRESET_EXTREME)) * 8; OUT["program_bits_xz"] = prog_bits
    def per_page(pages, name):
        alph = {ch_ for p in pages for l in p for w in l for ch_ in w}; whole = CW(alph); rows = []
        for pg in pages:
            nb = len(whole.bits); code_pages(whole, [pg]); warm = sum(whole.bits[nb:])
            c1 = CW(alph); code_pages(c1, [pg]); cold = sum(c1.bits); chars = sum(len(w) + 1 for l in pg for w in l)
            rows.append(dict(words=sum(len(l) for l in pg), chars=chars, warm_bits=warm, cold_bits=cold))
        big = [r for r in rows if r["words"] >= 100]
        f = lambda k: float(np.median([8 * r["chars"] / r[k] for r in big]))
        o = dict(pages=len(big), R8_warm_median=f("warm_bits"), R8_cold_median=f("cold_bits"),
                 R8_cold_with_program_median=float(np.median([8 * r["chars"] / (r["cold_bits"] + prog_bits) for r in big])),
                 best_cold=float(max(8 * r["chars"] / r["cold_bits"] for r in big)), median_chars=float(np.median([r["chars"] for r in big])), rows=rows)
        print(f"H3 {name:30s} pages>=100 words {len(big)} | median page {o['median_chars']:.0f} chars | R8 per page: given earlier pages {o['R8_warm_median']:.2f}, alone {o['R8_cold_median']:.2f} (best {o['best_cold']:.2f}), alone incl. program ({prog_bits} bits) {o['R8_cold_with_program_median']:.2f}", flush=True)
        return o
    OUT["H3"] = {"VMS own": per_page(OWN, "VMS own")}
    for k in LK: OUT["H3"][k] = per_page(sets[k], k[:30])
    json.dump(OUT, open(D / "out_cw_coder.json", "w"), indent=1)
    # ---------------- H2 regeneration (warm start), 10 seeds, per-seed scores, median primary
    h = len(OWN) // 2; real2 = {i: p for i, p in enumerate(OWN[h:])}; ref = battery(real2); rng0 = random.Random(0); boots = []
    for _ in range(100):
        ks = [rng0.randrange(len(real2)) for _ in real2]; boots.append(battery({j: real2[k] for j, k in enumerate(ks)}))
    tol = {n: 2 * float(np.nanstd([x[n] for x in boots])) for n in NAMES}
    alph = {ch_ for p in OWN for l in p for w in l for ch_ in w}; base = CW(alph); code_pages(base, OWN[:h]); scores, runs = [], []
    for s in range(10):
        c = copy.deepcopy(base); g = sample_pages(c, OWN[h:], random.Random(s)); r = battery({i: p for i, p in enumerate(g)}, seed=s)
        ok = {n: abs(r[n] - ref[n]) <= tol[n] for n in NAMES}; scores.append(sum(ok.values())); runs.append(r)
        print(f"  seed {s}: {sum(ok.values())}/12  fails {[n for n in NAMES if not ok[n]]}", flush=True)
    med = float(np.median(scores)); mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}
    OUT["H2"] = dict(ref=ref, tol=tol, scores=scores, median=med, mean=mean, verdict="regenerates" if med >= 11 else "does not regenerate")
    print(f"H2 median {med}/12 -> {OUT['H2']['verdict']}")
    for n in NAMES: print(f"  {n:20s} CW sample mean {mean[n]:8.3f}  real 2nd half {ref[n]:8.3f}  tol {tol[n]:.3f}")
    json.dump(OUT, open(D / "out_cw_coder.json", "w"), indent=1)
    # secondary: page-wise (real history, one sampled page at a time)
    c = copy.deepcopy(base); rng = random.Random(99); gen = {}
    for i, pg in enumerate(OWN[h:]):
        snap = copy.deepcopy(c); gen[i] = sample_pages(snap, [pg], rng)[0]; code_pages(c, [pg])
    r = battery(gen); ok = {n: abs(r[n] - ref[n]) <= tol[n] for n in NAMES}
    OUT["H2_pagewise"] = dict(battery=r, passed=ok, score=sum(ok.values())); print(f"page-wise (real history): {sum(ok.values())}/12 fails {[n for n in NAMES if not ok[n]]}")
    for n in NAMES: print(f"  {n:20s} page-wise {r[n]:8.3f}  real {ref[n]:8.3f}")
    json.dump(OUT, open(D / "out_cw_coder.json", "w"), indent=1)
