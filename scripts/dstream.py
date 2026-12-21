"""Registered 2026-12-06 (NOTES): Dstream = cross-space glyph chain (ML) + line cache (ML). Fit half -> held half. -> reports/dstream.json"""
import sys, json, math, random, pickle, pathlib, zlib, collections, multiprocessing as mp
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, yardstick2 as Y
D_ = 0.75; BOS, SP = "^", "_"
def half(P, key, h): return [p for p in P if zlib.crc32(key(p).encode()) % 2 == h]
class Chain:
    def __init__(self, lines, k, G):
        self.k, self.G = k, G; self.c = [collections.defaultdict(collections.Counter) for _ in range(k)]
        self.V = set()
        for l in lines:
            s = self.seq(l)
            for i in range(1, len(s)):
                for o in range(k):
                    ctx = tuple(s[max(0, i - o):i]) if o else ()
                    if o and i - o < 0: continue
                    self.c[o][ctx][s[i]] += 1
                self.V.add(s[i])
        self.V = sorted(self.V); self.cache = {}
    def seq(self, l):
        s = [BOS] * (self.k - 1) if self.k > 1 else []
        s = [BOS] * max(1, self.k - 1)
        for j, w in enumerate(l):
            s += list(self.G(w)) + [SP]
        return s
    def p(self, ctx, x):
        key = (ctx, x)
        if key in self.cache: return self.cache[key]
        pr = 1.0 / (len(self.V) + 1)
        for o in range(self.k):
            cx = tuple(ctx[len(ctx) - o:]) if o else ()
            t = self.c[o].get(cx)
            if not t: continue
            n = sum(t.values()); u = len(t); pr = max(t.get(x, 0) - D_, 0) / n + D_ * u / n * pr
        self.cache[key] = pr; return pr
    def dist(self, ctx):
        return [(x, self.p(ctx, x)) for x in self.V]
    def wordlogp(self, ctx, w):
        lp = 0.0; ctx = list(ctx)
        for x in list(self.G(w)) + [SP]:
            lp += math.log2(self.p(tuple(ctx[-(self.k - 1):]) if self.k > 1 else (), x)); ctx.append(x)
        return lp, ctx
def line_logp(ch, l, lam):
    ctx = [BOS] * max(1, ch.k - 1); tot = 0.0
    for j, w in enumerate(l):
        lpc, nctx = ch.wordlogp(ctx, w)
        if j > 0 and lam > 0:
            pc = sum(1 for v in l[:j] if v == w) / j
            tot += math.log2(lam * pc + (1 - lam) * 2 ** lpc)
        else: tot += lpc
        ctx = nctx
    return tot
def gen_line(ch, n, lam, rng):
    ctx = [BOS] * max(1, ch.k - 1); out = []
    for j in range(n):
        if j > 0 and lam > 0 and rng.random() < lam:
            w = rng.choice(out); ctx += list(ch.G(w)) + [SP]; out.append(w); continue
        units = []
        for _ in range(40):
            d = ch.dist(tuple(ctx[-(ch.k - 1):]) if ch.k > 1 else ()); x = rng.choices([a for a, _ in d], [b for _, b in d])[0]
            if x == BOS: continue
            ctx.append(x)
            if x == SP: break
            units.append(x)
        if not units: units = ["o"]
        out.append("".join(units))
    return out
def fit(fitP, G, keyf):
    inA = [l for p in fitP if zlib.crc32(("i" + keyf(p)).encode()) % 2 == 0 for l in p["lines"]]
    inB = [l for p in fitP if zlib.crc32(("i" + keyf(p)).encode()) % 2 == 1 for l in p["lines"]]
    best = None
    for k in (2, 3, 4):
        ch = Chain(inA, k, G); ll = sum(line_logp(ch, l, 0) for l in inB)
        if best is None or ll > best[1]: best = (k, ll)
    k = best[0]; chA = Chain(inA, k, G)
    lamb = max(((lm, sum(line_logp(chA, l, lm) for l in inB)) for lm in (0, .01, .02, .04, .06, .08, .1, .15, .2, .3)), key=lambda t: t[1])[0]
    return k, lamb, Chain([l for p in fitP for l in p["lines"]], k, G)
def dl_bits(ch):
    nz = sum(len(t) for o in ch.c for t in o.values()); return int(nz * (math.log2(len(ch.V) + 1) + 8) + 8)
def run_text(name, P, keyf, G, cls_, seeds=(1, 2, 3, 4, 5), tak=None):
    C.set_text_class(cls_); fitP, held = half(P, keyf, 0), half(P, keyf, 1)
    k, lam, ch = fit(fitP, G, keyf)
    nw = sum(len(l) for p in held for l in p["lines"])
    bits = {f"lam={lm}": -sum(line_logp(ch, l, lm) for p in held for l in p["lines"]) / nw for lm in (0, lam)}
    out = dict(k=k, lam=lam, dl_bits=dl_bits(ch), held_bits_per_word=bits, held_words=nw)
    print(name, out, flush=True); return out, fitP, held, ch
def score_gen(args):
    name, cls_, held, ch, lam, seed = args
    C.set_text_class(cls_); rng = random.Random(seed)
    P = [C.cp(p, [gen_line(ch, len(l), lam, rng) for l in p["lines"]]) for p in held]
    return name, Y.score((name, cls_, P, cls_ != "plant"))[1]
if __name__ == "__main__":
    V = C.vms_pages("ZL"); T = C.vms_pages("T"); fk = lambda p: p["meta"]["folio"]
    res = {}
    info, fitP, held, ch = run_text("VMS", V, fk, C.glyphs, "VMS"); res["model"] = info
    Th = half(T, fk, 1)
    jobs = [("VMS held", "VMS", held, None, None, None), ("Tak held", "Takahashi", Th, None, None, None)]
    scored = {}
    for nm, cl, P_, *_ in jobs: scored[nm] = Y.score((nm, cl, P_, True))[1]
    variants = {"Dstream": info["lam"], "chain-only": 0.0}
    gj = [(f"{v}:{s}", "VMS", held, ch, lm, s) for v, lm in variants.items() for s in (1, 2, 3, 4, 5)]
    # cache-only ablation: k=1 chain (unigram over units) + fitted lam
    ch1 = Chain([l for p in fitP for l in p["lines"]], 1, C.glyphs); gj += [(f"cache-only:{s}", "VMS", held, ch1, info["lam"], s) for s in (1, 2, 3, 4, 5)]
    # Latin control
    B = pickle.load(open(C.CACHE, "rb"))["Bible:Latin"]
    for i, p in enumerate(B): p.setdefault("meta", {}); p["meta"]["folio"] = f"L{i}"
    C.set_text_class("Bible:Latin"); linfo, lfit, lheld, lch = run_text("Latin", B, fk, C.glyphs, "Bible:Latin"); res["latin_model"] = linfo
    scored["Latin held"] = Y.score(("Latin held", "Bible:Latin", lheld, False))[1]
    gj += [(f"LatinStream:{s}", "Bible:Latin", lheld, lch, linfo["lam"], s) for s in (1, 2, 3, 4, 5)]
    with mp.Pool(2) as pool:
        for nm, sc in pool.map(score_gen, gj, chunksize=1): scored[nm] = sc
    res["scored"] = scored; json.dump(res, open(R / "reports/dstream_raw.json", "w"), indent=1); print("done")
