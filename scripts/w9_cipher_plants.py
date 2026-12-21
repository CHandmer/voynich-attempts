"""Registered 2026-12-03 (NOTES): W9 on plaintext Latin herbal/Bible and on cc.cipher plants over them. -> reports/w9_cipher_plants.json"""
import sys, json, random, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import zlib, census as C, cc
C.set_text_class("plant")   # non-EVA: glyphs = characters
row = next(r for r in C.ROWS if r["id"] == "W9")
def pages(lines_pages): return [dict(lines=[l for l in pg if l], meta={}, pstart=[False] * len(pg)) for pg in lines_pages]
def cov(P):
    W = collections.Counter(w for p in P for l in p["lines"] for w in l); topw = {w for w, _ in W.most_common(30)}
    RR = collections.Counter(w[1:] for p in P for l in p["lines"] for w in l); topr = {r for r, _ in RR.most_common(60)}
    pr = [(a, b) for p in P for l in p["lines"] for a, b in zip(l, l[1:])]
    return float(np.mean([a in topw and b[1:] in topr for a, b in pr]))
def score(name, P):
    rng = random.Random(name); s = C.summarise(C.terms(row, P, rng)); s["coverage"] = cov(P); s["ntok"] = C.ntok(P)
    print(f"{name:34s} E {s['E']:+.4f} z {s['z']:+6.1f} cov {s['coverage']:.3f} n {s['ntok']}", flush=True); return s
if __name__ == "__main__":
    out = {}
    pt = {k: cc.plaintext(k) for k in ("herbal", "bible")}
    for k, w in pt.items(): out[f"plain:{k}"] = score(f"plain:{k}", pages(cc.layout(w, 7)))
    for px in ("herbal", "bible"):
        for sh in ("short", "long"):
            for ro in ("native", "respaced"):
                for sd in range(3):
                    rng = random.Random(zlib.crc32(f"{px}|{sh}|{ro}".encode()) + sd); words, meta = cc.cipher(pt[px], sh, ro, rng)
                    nm = f"cipher:{px}:{sh}/{ro}:s{sd}"; out[nm] = score(nm, pages(cc.layout(words, sd + 7))); out[nm]["meta"] = meta
    json.dump(out, open(R / "reports/w9_cipher_plants.json", "w"), indent=1)
