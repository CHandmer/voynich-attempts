"""Registered 2026-12-06 (NOTES, PRE-REGISTERED Dshape): slot grammar chained across the space + line cache.
ML-fitted on the fit half (crc32 % 2 == 0), scored on the held half under yardstick2 rules. -> reports/dshape_raw.json"""
import sys, json, math, random, pathlib, zlib, collections, multiprocessing as mp
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, yardstick2 as Y
from core_syllable import dec
from dstream import half
def prevkey(w):
    if w is None: return "^"
    p, c, s = dec(w); return s if s else "0" + w[-1]
def jkey(prev, p): return ("^" if prev is None else prev[-1]) if p == "" else "-"
class Tab:
    """P(x | ctx) = (c + a*Pm(x)) / (n + a); Pm = add-0.5 marginal with an OOV slot."""
    def __init__(self, a): self.a = a; self.c = collections.defaultdict(collections.Counter); self.m = collections.Counter()
    def add(self, ctx, x): self.c[ctx][x] += 1; self.m[x] += 1
    def fin(self): self.N = sum(self.m.values()); self.V = len(self.m); self.keys = list(self.m); self.wts = [self.m[k] for k in self.keys]
    def pm(self, x): return (self.m.get(x, 0) + 0.5) / (self.N + 0.5 * (self.V + 1))
    def p(self, ctx, x):
        t = self.c.get(ctx); n = sum(t.values()) if t else 0
        return ((t.get(x, 0) if t else 0) + self.a * self.pm(x)) / (n + self.a)
    def draw(self, ctx, rng):
        t = self.c.get(ctx); n = sum(t.values()) if t else 0
        if t and rng.random() < n / (n + self.a): k = list(t); return rng.choices(k, [t[x] for x in k])[0]
        return rng.choices(self.keys, self.wts)[0]
class Shape:
    def __init__(self, lines, a):
        self.P, self.Cc, self.S = Tab(a), Tab(a), Tab(a)
        for l in lines:
            prev = None
            for w in l:
                p, c, s = dec(w); self.P.add(prevkey(prev), p); self.Cc.add((p, jkey(prev, p)), c); self.S.add(c, s); prev = w
        for t in (self.P, self.Cc, self.S): t.fin()
    def wlogp(self, prev, w):
        p, c, s = dec(w)
        return math.log2(self.P.p(prevkey(prev), p)) + math.log2(self.Cc.p((p, jkey(prev, p)), c)) + math.log2(self.S.p(c, s))
    def gen(self, prev, rng):
        p = self.P.draw(prevkey(prev), rng); c = self.Cc.draw((p, jkey(prev, p)), rng); s = self.S.draw(c, rng); return p + c + s
    def dl_bits(self):
        tot = 0
        for t in (self.P, self.Cc, self.S): tot += sum(len(x) for x in t.c.values()) * (math.log2(t.V + 1) + 8)
        return int(tot + 16)
def line_logp(m, l, lam):
    tot = 0.0; prev = None
    for j, w in enumerate(l):
        lp = m.wlogp(prev, w)
        if j > 0 and lam > 0: tot += math.log2(lam * sum(v == w for v in l[:j]) / j + (1 - lam) * 2 ** lp)
        else: tot += lp
        prev = w
    return tot
def gen_line(m, n, lam, rng):
    out = []; prev = None
    for j in range(n):
        w = rng.choice(out) if j > 0 and lam > 0 and rng.random() < lam else m.gen(prev, rng)
        out.append(w); prev = w
    return out
LAMS = (0, .01, .02, .04, .06, .08, .1, .15, .2, .3)
def fit(fitP, keyf):
    sp = lambda h: [l for p in fitP if zlib.crc32(("i" + keyf(p)).encode()) % 2 == h for l in p["lines"]]
    A, B = sp(0), sp(1); best = None
    for a in (0.5, 1, 2, 5):
        mA = Shape(A, a)
        for lm in LAMS:
            ll = sum(line_logp(mA, l, lm) for l in B)
            if best is None or ll > best[2]: best = (a, lm, ll)
    a, lam, _ = best; return a, lam, Shape([l for p in fitP for l in p["lines"]], a)
def score_gen(args):
    name, held, m, lam, seed = args
    C.set_text_class("VMS"); rng = random.Random(seed)
    P = [C.cp(p, [gen_line(m, len(l), lam, rng) for l in p["lines"]]) for p in held]
    return name, Y.score((name, "VMS", P, True))[1]
if __name__ == "__main__":
    C.set_text_class("VMS"); V = C.vms_pages("ZL"); fk = lambda p: p["meta"]["folio"]
    fitP, held = half(V, fk, 0), half(V, fk, 1)
    a, lam, m = fit(fitP, fk)
    nw = sum(len(l) for p in held for l in p["lines"])
    bits = {f"lam={x}": -sum(line_logp(m, l, x) for p in held for l in p["lines"]) / nw for x in (0, lam)}
    info = dict(alpha=a, lam=lam, dl_bits=m.dl_bits(), dstream_dl_bits=36469, held_bits_per_word=bits, held_words=nw); print(info, flush=True)
    rng = random.Random(0); print([gen_line(m, 8, lam, rng) for _ in range(3)], flush=True)
    jobs = [(f"Dshape:{s}", held, m, lam, s) for s in (1, 2, 3, 4, 5)] + [(f"Dshape-nocache:{s}", held, m, 0.0, s) for s in (1, 2, 3, 4, 5)]
    with mp.Pool(2) as pool: scored = dict(pool.map(score_gen, jobs, chunksize=1))
    old = json.load(open(R / "reports/dstream_raw.json"))["scored"]; scored["VMS held"] = old["VMS held"]; scored["Tak held"] = old["Tak held"]
    json.dump(dict(model=info, scored=scored), open(R / "reports/dshape_raw.json", "w"), indent=1); print("done")
