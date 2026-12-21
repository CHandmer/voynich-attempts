"""Post hoc checks on glyph lumping v2 (NOTES 2026-11-24, advisor): power on real variants; paragraph-first-line covariate; body lines only; per-token first-line shares."""
import sys, os, json, pathlib, collections
os.environ["LUMP_V2"] = "1"
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import glyph_lump as G, info_ledger as IL
from phonotactics import INV, toks
U = sorted(INV["T2"], key=len, reverse=True); unit = lambda w: toks(w, U)
show = ["p/t", "f/k", "f/p", "k/p", "f/t", "ckh/cph", "cph/cth", "ckh/cth", "k/t", "ch/sh", "o/y"]
def row(r, k): x = r.get(k); return None if x is None else (round(x["nb"], 3), round(x["lo"], 3), round(x["pg"], 3), x["n"])
G.MINN = 10
for c, ks in (("Chaucer (enm)", ["i/y"]), ("Maerlant (dum)", ["d/t"])):
    r = G.analyse(G.ctrl_pages(c), list); print("real variant", c, {k: row(r, k) for k in ks})
G.MINN = 20
pg = IL.get("VMS"); tot = collections.Counter(); fl = collections.Counter()
for p, s, ls in pg:
    for ws, ps, st in ls:
        for w in ws: tot[w] += 1; fl[w] += ps
cov = {w: fl[w] / tot[w] for w in tot}
def pages(sel, body=False): return [(p, [l[0] for l in ls if not (body and l[1])]) for p, s, ls in pg if sel is None or s.startswith(sel + "|")]
for name, sel in (("pooled", None), ("A", "A"), ("B", "B")):
    rc = G.analyse(pages(sel), unit, cov=cov); rb = G.analyse(pages(sel, True), unit)
    print(name, "covariate :", {k: row(rc, k) for k in show}); print(name, "body only :", {k: row(rb, k) for k in show})
    if name == "pooled": print("  top by lo (cov):", [(k, round(rc[k]["lo"], 3)) for k in G.rank(rc)[:8]]); print("  top by lo (body):", [(k, round(rb[k]["lo"], 3)) for k in G.rank(rb)[:8]])
gt = collections.Counter(); gf = collections.Counter()
for p, s, ls in pg:
    for ws, ps, st in ls:
        for w in ws:
            for g in unit(w): gt[g] += 1; gf[g] += ps
allshare = sum(gf.values()) / sum(gt.values())
print("per-token share in para-first lines: all glyphs", round(allshare, 3), {g: round(gf[g] / gt[g], 3) for g in ("k", "t", "p", "f", "ckh", "cth", "cph", "cfh")})
