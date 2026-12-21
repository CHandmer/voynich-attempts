"""Calibration (registered with the CW coder, NOTES 2026-11-22): G2 self-citation re-implemented with exact accounting of the
bits of every random choice (path entropy). Path entropy per word is an upper bound on the entropy of the text given the
procedure and its tables (several paths can give one text). Same logic as shootout.G2 / mutate; checked to give identical text."""
import sys, math, random, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import shootout as SH
units = SH.units  # same unit split as shootout.mutate
L2 = math.log2
def mutate_b(w, k, rng):
    u = list(units(w)); b = 0.0
    for _ in range(k):
        op = rng.random()
        if op < 0.6 and u:
            b -= L2(0.6); i = rng.randrange(len(u)); b += L2(len(u)); g = SH.SIMMAP.get(u[i])
            if g: opts = [x for x in g if x != u[i]] or g; u[i] = rng.choice(opts); b += L2(len(opts))
            else: u[i] = rng.choice(["o", "e", "y", "d", "l", "ch"]); b += L2(6)
        elif op < 0.8:
            b -= L2(0.2 if u else 0.8)
            if u and u[0] in ("q", "o", "y") and len(u) > 2: u = u[1:]
            else:
                x = rng.choice(["q", "o", "y", "d", "s"]); b += L2(5)
                r = rng.random() < 0.5
                if not u or u[0] != "o": b += 1; u = [x] + (["o"] if r else []) + u
                else: u = [x] + u
        else:
            b -= L2(0.2)
            if u and u[-1] in ("y", "l", "r", "n", "s", "m") and len(u) > 2: u = u[:-1]
            else: u = u + [rng.choice(["y", "dy", "l", "r", "in", "iin"])]; b += L2(6)
    return ("".join(u) or w), b
def G2b(seed):
    rng = random.Random(seed); out = {}; bits = 0.0; nw = 0
    ds = list(SH.DDIST); dw = np.array([SH.DDIST[x] for x in ds], float); dw /= dw.sum()
    tot = {id(c): sum(c.values()) for c in (SH.FIRST, SH.MID)}
    for k, lens in SH.shape(rng):
        page = []
        for n in lens:
            w0 = SH.draw(rng, SH.FIRST); bits -= L2(SH.FIRST[w0] / tot[id(SH.FIRST)]); line = [w0]; nw += 1
            for _ in range(n - 1):
                d = int(rng.choices(ds, weights=dw)[0]); bits -= L2(dw[ds.index(d)])
                recent = [w for l in page[-3:] for w in l]; earlier = [w for l in page for w in l]
                if d >= 4 or not earlier: w = SH.draw(rng, SH.MID); bits -= L2(SH.MID[w] / tot[id(SH.MID)])
                else:
                    if recent:
                        r = rng.random() < 0.7; src = rng.choice(recent if r else earlier); bits -= L2(0.7 / len(recent) if r else 0.3 / len(earlier))
                    else:
                        src = rng.choice(earlier); bits += L2(len(earlier))
                    w, b = mutate_b(src, d, rng); bits += b
                line.append(w); nw += 1
            page.append(line)
        out[k] = page
    return out, bits, nw
if __name__ == "__main__":
    for s in range(3):
        a = SH.GENS["G2 self-citation"](s); b, bits, nw = G2b(s)
        same = all(a[k] == b[k] for k in a)
        print(f"seed {s}: identical to shootout.G2: {same}; path entropy {bits / nw:.2f} bits/word over {nw} words")
