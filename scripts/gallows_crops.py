"""Gallows-only crops for the k/t/p/f retest (NOTES.md pre-registration). Differences from glyph_dump: window centred on the glyph (CTC + OFFSET)
with half-width 0.45 x x-band height regardless of neighbours (gallows are wide), vertical window extended upward by 0.9 x band (ascender + loops),
soft ink (background minus pixel minus the crop median, no fixed noise floor, no morphological opening), 64 px. Also k/t/p/f's previous/next glyph for context matching,
and o crops cut the same way (negative-control material). -> data/glyphs/gallows64.npz"""
import re, glob, pathlib, sys, numpy as np
from PIL import Image
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
from glyph_separability import background, OFFSET
SZ = 64; WANT = set("ktpfo")
def soft(cr):
    a = np.asarray(cr, np.float32); a = np.clip(a - np.median(a), 0, None); hi = np.percentile(a, 99.5) + 1e-3; a = np.clip(a / hi, 0, 1) ** 0.7
    h, w = a.shape; s = (SZ - 2) / max(h, w); im = Image.fromarray((a * 255).astype(np.uint8)).resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
    out = np.zeros((SZ, SZ), np.uint8); out[(SZ - im.size[1]) // 2:(SZ - im.size[1]) // 2 + im.size[1], (SZ - im.size[0]) // 2:(SZ - im.size[0]) // 2 + im.size[0]] = np.asarray(im)
    return out
def crops(min_gc=0.9, o_max=6000):
    X, L, PV, NX, SRC = [], [], [], [], []; no = 0
    for x in sorted(glob.glob(str(D / "glyphs/alto/*.xml"))):
        t = open(x).read(); st = pathlib.Path(x).stem; G = []
        for m in re.finditer(r'<Glyph [^>]*CONTENT="([^"]*)" HPOS="(\d+)"[^>]*GC="([\d.]+)"|<SP [^>]*HPOS="(\d+)"', t):
            if m.group(4) is not None:
                if G and G[-1][0] != " ": G.append((" ", int(m.group(4)) - OFFSET, 1.0))
            else: G.append((m.group(1), int(m.group(2)), float(m.group(3))))
        if not any(g[0] in "ktpf" for g in G): continue
        im = Image.open(D / f"ocr/frags/{st}.png").convert("L"); a = np.asarray(im, float); H, W = a.shape
        vals, cnt = np.unique(a.astype(int), return_counts=True); fill = vals[cnt.argmax()]; valid = np.abs(a - fill) > 0.5
        a2 = a.copy(); a2[~valid] = np.median(a[valid]) if valid.any() else fill
        ink = np.clip(background(a2, min(41, H // 2 * 2 + 1)) - a2, 0, None) * valid
        rows = (ink > 20).sum(1); ok = np.where(rows > 0.15 * rows.max())[0] if rows.max() > 0 else []
        if len(ok) < 4: continue
        y0, y1 = ok.min(), ok.max(); bh = y1 - y0
        Y0, Y1 = max(0, int(y0 - 0.9 * bh)), min(H, int(y1 + 0.25 * bh))
        for i, (c, p0, gc) in enumerate(G):
            if c not in WANT or gc < min_gc: continue
            if c == "o":
                if no >= o_max: continue
                no += 1
            p = p0 + OFFSET; L0, R0 = int(max(0, p - 0.45 * bh)), int(min(W, p + 0.45 * bh))
            if R0 - L0 < 0.6 * bh: continue
            X.append(soft(ink[Y0:Y1, L0:R0])); L.append(c); SRC.append(st)
            PV.append(G[i - 1][0] if i else " "); NX.append(G[i + 1][0] if i + 1 < len(G) else " ")
    return np.array(X), np.array(L), np.array(PV), np.array(NX), np.array(SRC)
if __name__ == "__main__":
    X, L, PV, NX, SRC = crops(); np.savez_compressed(D / "glyphs/gallows64.npz", x=X, label=L, pv=PV, nx=NX, src=SRC)
    import collections; print(len(X), collections.Counter(L.tolist()))
