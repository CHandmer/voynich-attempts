"""POST-HOC (2026-11-21), after b_rare_sections.py: the swap-chain family null diffuses across a connected 1-edit web (VMS: family null 0.334 ~ token
shuffle 0.314), so it does not hold family structure fixed. Null-free check: for rare types with >= 1 one-edit neighbour, predict each token's section
from (a) global section shares, (b) its family's pooled profile (neighbours only), (c) its own type's other tokens (leave-one-out), each smoothed with
alpha = 2 x global. Report bits gained per token over global. Copy-like: own ~ family. Section-specific beyond family: own >> family."""
import sys, json, math, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import colocality as CL
SEC = ["herbal", "biological", "stars/recipes", "text only"]; A = 2.0
def loo(tokens, name):
    cnt = Counter(t for t, _ in tokens); prof = defaultdict(lambda: np.zeros(4))
    for t, s in tokens: prof[t][s] += 1
    g = sum(prof.values()); g = g / g.sum(); types = sorted(cnt); rare = [t for t in types if 5 <= cnt[t] <= 14]
    d = cdist(rare, types, scorer=Levenshtein.distance, score_cutoff=1, workers=8)
    Hg = Hf = Ho = Hfo = 0.0; n = 0; nt = 0
    for r, t in enumerate(rare):
        nbs = [types[j] for j in np.where(d[r] == 1)[0]]
        if not nbs: continue
        nt += 1; F = sum(prof[x] for x in nbs)
        pf = (F + A * g) / (F.sum() + A)
        for s in range(4):
            c = int(prof[t][s])
            if not c: continue
            own = prof[t].copy(); own[s] -= 1; po = (own + A * g) / (own.sum() + A)
            pfo = (own + F + A * g) / (own.sum() + F.sum() + A)
            Hg -= c * math.log2(g[s]); Hf -= c * math.log2(pf[s]); Ho -= c * math.log2(po[s]); Hfo -= c * math.log2(pfo[s]); n += c
    r = dict(types=nt, tokens=n, gain_family=(Hg - Hf) / n, gain_own=(Hg - Ho) / n, gain_own_plus_family=(Hg - Hfo) / n)
    print(f"{name:28s} rare types w/ family {nt:4d}, tokens {n:5d} | bits/token over global: family {r['gain_family']:+.3f}  own(LOO) {r['gain_own']:+.3f}  own+family {r['gain_own_plus_family']:+.3f}", flush=True)
    return r
if __name__ == "__main__":
    own = json.load(open(R / "data/ocr/own_transcription.json")); P = json.load(open(R / "site/data/pages.json")); sec = {"%03d" % p["i"]: p.get("section") for p in P}
    toks = []
    for k in sorted(own):
        w = [x for _, t in own[k] for x in t.split() if x and "?" not in x]
        if len(w) >= 60 and sum(x.endswith("edy") for x in w) / len(w) >= 0.05 and sec.get(k) in SEC: toks += [(x, SEC.index(sec[k])) for x in w]
    enc = CL.enc_pages([[t for t, _ in toks]])[0]; toks = [(e, s) for e, (_, s) in zip(enc, toks)]; sizes = Counter(s for _, s in toks)
    OUT = {"VMS B": loo(toks, "VMS own OCR, B pages")}
    import multilang_stats as M, shootout as SH
    C = M.corpora(10 ** 9)
    for k in ["Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Latin (Descartes+Pliny)", "English (KJV)", "Italian (Dante)", "Middle High German (gmh)"]:
        L = [x for x in C[k] if x][:sum(sizes.values())]; lt, i = [], 0
        for s in range(4): lt += [(w, s) for w in L[i:i + sizes[s]]]; i += sizes[s]
        OUT[k] = loo(lt, k[:28])
    G = [w for v in SH.GENS["G2 self-citation"](0).values() for l in v for w in l]; G = CL.enc_pages([G])[0]; gt, i = [], 0
    for s in range(4): gt += [(w, s) for w in G[i:i + sizes[s]]]; i += sizes[s]
    OUT["G2 (no sections; expect ~0)"] = loo(gt, "G2 self-citation (4 blocks)")
    json.dump(OUT, open(R / "data/out_b_rare_loo.json", "w"), indent=1)
