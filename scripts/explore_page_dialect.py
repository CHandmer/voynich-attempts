"""EXPLORATORY (2026-11-21): is page-level look-alike clustering (E(1)) just page-specific spelling habits?
Each page is regenerated word by word from a glyph-trigram model = that page's own trigram counts + global counts rescaled to the page's mass
(50/50, fixed a priori), same word count. If E(1) and z(>=3) match the real VMS, family clustering = page-level spelling drift.
Controls: global-only trigram (no page drift); Latin and KJV through the same procedure. -> data/out_page_dialect.json"""
import sys, json, pathlib, random, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import colocality as CL, multilang_stats as M
B, E_ = "\x02", "\x03"
def tri(words):
    c = Counter()
    for w in words:
        s = [B, B] + list(w) + [E_]
        for a, b, x in zip(s, s[1:], s[2:]): c[(a, b, x)] += 1
    return c
def sample(model, n, rng):
    ctx = {}
    for (a, b, x), v in model.items(): ctx.setdefault((a, b), []).append((x, v))
    ctx = {k: ([x for x, _ in v], np.cumsum([w for _, w in v])) for k, v in ctx.items()}; out = []
    while len(out) < n:
        a, b, w = B, B, []
        while True:
            ks, cs = ctx[(a, b)]; x = ks[int(np.searchsorted(cs, rng.random() * cs[-1], side="right"))]
            if x == E_ or len(w) > 25: break
            w.append(x); a, b = b, x
        if w: out.append("".join(w))
    return out
def regen(pages, rng, page_weight=0.5):
    G = tri([w for p in pages for w in p]); gt = sum(G.values()); out = []
    for p in pages:
        if page_weight == 0: out.append(sample(G, len(p), rng)); continue
        P = tri(p); pt = sum(P.values()); m = Counter({k: v * (pt / gt) for k, v in G.items()})
        for k, v in P.items(): m[k] += v
        out.append(sample(m, len(p), rng))
    return out
if __name__ == "__main__":
    rng = random.Random(0); OUT = {}
    own = json.load(open(R / "data/ocr/own_transcription.json"))
    P = [p for p in ([w for _, t in own[sc] for w in t.split() if w and "?" not in w] for sc in sorted(own)) if len(p) >= 60]
    isB = lambda p: sum(w.endswith("edy") for w in p) / len(p) >= 0.05; E = CL.enc_pages(P)
    for lab, sel in (("A", lambda p: not isB(p)), ("B", isB)):
        pg = [e for e, p in zip(E, P) if sel(p)]
        OUT[f"VMS {lab} real"] = CL.analyse(pg, f"VMS {lab} real")
        OUT[f"VMS {lab} page-trigram"] = CL.analyse(regen(pg, rng), f"VMS {lab} page-trigram regen")
        OUT[f"VMS {lab} global-trigram"] = CL.analyse(regen(pg, rng, 0), f"VMS {lab} global-trigram regen")
    seq = [len(p) for p in P]; C = M.corpora(10 ** 9)
    for k in ["Latin (Descartes+Pliny)", "English (KJV)"]:
        w = [x for x in C[k] if x][:35000]; pg, i = [], 0
        while i < len(w): n = seq[len(pg) % len(seq)]; pg.append(w[i:i + n]); i += n
        OUT[k + " page-trigram"] = CL.analyse(regen(pg, rng), k[:20] + " page-trigram regen")
    json.dump(OUT, open(R / "data/out_page_dialect.json", "w"), indent=1)
