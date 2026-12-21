"""Owed since 2026-12-06 (NOTES, yardstick2 'Deferred'): held-out bits/word for DMark, the census (prefix, suffix) Markov generator.
Same fit/held page split as Dstream (crc32 of folio). DMark's own probability uses the deterministic CS.dec path, so it is a lower bound
on the generator's string probability; unseen pairs/cores get 0. To make a proper code length it is mixed with the Dstream glyph chain:
p(w) = (1-eps) p_DMark(w) + eps p_chain(w), eps tuned on an inner split of the fit half. -> reports/dmark_heldout.json"""
import sys, json, math, zlib, collections, pathlib
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, dstream as DS, core_syllable as CS

class DMark:
    def __init__(self, lines):
        self.dec = {}
        pair = lambda w: self.d(w)[0::2]
        self.M = collections.Counter(pair(w) for l in lines for w in l); self.N = sum(self.M.values())
        self.F = collections.Counter(pair(l[0]) for l in lines if l); self.NF = sum(self.F.values())
        self.Tr = collections.defaultdict(collections.Counter)
        for l in lines:
            for a, b in zip(l, l[1:]): self.Tr[pair(a)][pair(b)] += 1
        self.Co = collections.Counter(self.d(w)[1] for l in lines for w in l); self.NC = sum(self.Co.values())
    def d(self, w):
        if w not in self.dec: self.dec[w] = CS.dec(w)
        return self.dec[w]
    def p(self, prev, w):
        pre, core, suf = self.d(w); pr = (pre, suf)
        if prev is None: pp = self.F[pr] / self.NF
        else:
            q = self.d(prev); t = self.Tr.get((q[0], q[2]))
            pm = self.M[pr] / self.N
            pp = 0.9 * t[pr] / sum(t.values()) + 0.1 * pm if t else pm
        return pp * self.Co[core] / self.NC

def line_bits(ch, dm, l, eps, stats=None):
    ctx = [DS.BOS] * max(1, ch.k - 1); tot = 0.0; prev = None
    for w in l:
        lpc, nctx = ch.wordlogp(ctx, w); pd = dm.p(prev, w)
        if stats is not None: stats["covered"] += pd > 0; stats["n"] += 1
        tot += math.log2((1 - eps) * pd + eps * 2 ** lpc)
        ctx = nctx; prev = w
    return tot

if __name__ == "__main__":
    V = C.vms_pages("ZL"); fk = lambda p: p["meta"]["folio"]; C.set_text_class("VMS")
    fitP, held = DS.half(V, fk, 0), DS.half(V, fk, 1)
    inA = [l for p in fitP if zlib.crc32(("i" + fk(p)).encode()) % 2 == 0 for l in p["lines"]]
    inB = [l for p in fitP if zlib.crc32(("i" + fk(p)).encode()) % 2 == 1 for l in p["lines"]]
    k = 3  # Dstream's fitted order (reports/dstream.json)
    chA, dmA = DS.Chain(inA, k, C.glyphs), DMark(inA)
    grid = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0)
    tune = {e: sum(line_bits(chA, dmA, l, e) for l in inB) for e in grid}
    eps = max(tune, key=tune.get)
    fitL = [l for p in fitP for l in p["lines"]]; ch, dm = DS.Chain(fitL, k, C.glyphs), DMark(fitL)
    nw = sum(len(l) for p in held for l in p["lines"]); st = collections.Counter()
    bits = {f"eps={e}": -sum(line_bits(ch, dm, l, e, st if e == 0.9 else None) for p in held for l in p["lines"]) / nw for e in (0.5, 0.9, 0.95, 0.99, 1.0)}
    # covered tokens only (held half): DMark-path bits vs chain bits on the same tokens
    cov = dict(n=0, dmark=0.0, chain=0.0)
    for p in held:
        for l in p["lines"]:
            ctx = [DS.BOS] * max(1, ch.k - 1); prev = None
            for w in l:
                lpc, nctx = ch.wordlogp(ctx, w); pd = dm.p(prev, w)
                if pd > 0: cov["n"] += 1; cov["dmark"] -= math.log2(pd); cov["chain"] -= lpc
                ctx = nctx; prev = w
    covered = dict(tokens=cov["n"], dmark_bits_per_word=round(cov["dmark"] / cov["n"], 3), chain_bits_per_word=round(cov["chain"] / cov["n"], 3))
    out = dict(k=k, eps=eps, tune_bits_inB={str(e): round(-v / sum(len(l) for l in inB), 4) for e, v in tune.items()},
               held_bits_per_word=bits, held_words=nw, covered_tokens_only=covered, dmark_path_coverage=round(st["covered"] / st["n"], 4),
               dstream_reference=json.load(open(R / "reports/dstream.json"))["model"]["held_bits_per_word"],
               note="eps=1.0 is the Dstream chain alone (lam=0); DMark probability is a lower bound (single decomposition path).")
    json.dump(out, open(R / "reports/dmark_heldout.json", "w"), indent=1); print(json.dumps(out, indent=1))
