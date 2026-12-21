"""POST HOC (advisor, 2026-11-23): does Gemini's (first, last)-glyph sequence account for the B lag-2 dip?
Null NE: words permuted within (page, first T1 glyph, last T1 glyph) strata, so the edge-class sequence is held fixed.
C_k2 / C_main on full and edge-masked tokens. -> data/out_periodicity_posthoc.json"""
import sys, json, pathlib
import numpy as np
sys.argv = sys.argv[:1]; R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
import periodicity as P
orig = P.Text.__init__
def init(self, pages, kind, *a, **k):
    orig(self, pages, kind, *a, **k)
    toks = [t for p in pages for l in p for t in l]; ec = {}
    e = np.array([ec.setdefault((g[0], g[-1]), len(ec)) for g in (P.glyphs(t, "T1") for t in toks)])
    self.g0 = self.page * (len(ec) + 1) + e; self.o0 = np.argsort(self.g0, kind="stable")   # "N0" now means the NE null
P.Text.__init__ = init
def g1(w):
    g = P.glyphs(w, "T1"); return "".join(g[1:-1]) if len(g) > 2 else ""
out = {}; isB = lambda f: f.language == "B"
for nm, tr in (("B_full", None), ("B_masked", g1)):
    r = P.gem_test(P.gem_pages(isB), transform=tr, nulls=("N0",)); out[nm] = {c: r["N0"][c] for c in ("C_main", "C_osc", "C_k2", "Q10")}
    out[nm]["diff_k1_10"] = r["N0"]["diff"][:10]; print(nm, out[nm], flush=True)
json.dump(out, open(R / "data/out_periodicity_posthoc.json", "w"), indent=1)
