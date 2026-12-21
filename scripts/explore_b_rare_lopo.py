"""POST-HOC v2 (2026-11-21, advisor review of explore_b_rare_loo.py). Predict a rare token's section from
 (a) its own type's tokens on OTHER pages, (b) its family's tokens on OTHER pages, family = 1-edit neighbours in the rare band (5-14) only,
 with the family profile subsampled to the own profile's token count (like-for-like noise). Smoothing alpha = 2 x global.
 Negative control: G2 (no sections) should give ~0 on both. Positive: Latin/English own > 0. -> data/out_b_rare_lopo.json"""
import sys, json, math, pathlib, random, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import colocality as CL
SEC = ["herbal", "biological", "stars/recipes", "text only"]; A = 2.0
WIN = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--win=")), 0))
def near(p, q): return abs(int(p) - int(q)) <= WIN
def lopo(tokens, name, reps=20, seed=0):
    """tokens: (type, section, page)"""
    rng = random.Random(seed); cnt = Counter(t for t, _, _ in tokens)
    occ = defaultdict(list)
    for t, s, p in tokens: occ[t].append((s, p))
    g = np.bincount([s for _, s, _ in tokens], minlength=4) / len(tokens)
    rare = sorted(t for t in cnt if 5 <= cnt[t] <= 14); d = cdist(rare, rare, scorer=Levenshtein.distance, score_cutoff=1, workers=8)
    res = []
    for _ in range(reps):
        Hg = Hf = Ho = 0.0; n = 0; mass = []
        for r, t in enumerate(rare):
            nbs = [rare[j] for j in np.where(d[r] == 1)[0]]
            if not nbs: continue
            for s, p in occ[t]:
                own = [x for x, q in occ[t] if not near(q, p)]
                fam = [x for u in nbs for x, q in occ[u] if not near(q, p)]
                if not own or not fam: continue
                fam = rng.sample(fam, min(len(fam), len(own)))
                po = (np.bincount(own, minlength=4) + A * g) / (len(own) + A); pf = (np.bincount(fam, minlength=4) + A * g) / (len(fam) + A)
                Hg -= math.log2(g[s]); Ho -= math.log2(po[s]); Hf -= math.log2(pf[s]); n += 1; mass.append(len(fam))
        res.append(((Hg - Ho) / n, (Hg - Hf) / n, n, float(np.mean(mass))))
    a = np.array(res); r = dict(gain_own=float(a[:, 0].mean()), gain_family=float(a[:, 1].mean()), sd_family=float(a[:, 1].std()), tokens=int(a[0, 2]), family_tokens_used=float(a[0, 3]))
    print(f"{name:30s} tokens scored {r['tokens']:5d} (matched family size {r['family_tokens_used']:.1f}) | bits/token over global: own(other pages) {r['gain_own']:+.3f}  family(other pages, matched) {r['gain_family']:+.3f} ± {r['sd_family']:.3f}", flush=True)
    return r
def with_null(tokens, name, nperm=10):
    r = lopo(tokens, name, reps=10); pages = sorted({p for _, _, p in tokens}, key=str); lab = {}
    for t, s, p in tokens: lab[p] = s
    rng = random.Random(1); nu = []
    for k in range(nperm):
        perm = [lab[p] for p in pages]; rng.shuffle(perm); m = dict(zip(pages, perm))
        nu.append(lopo([(t, m[p], p) for t, s, p in tokens], "   (page-section labels permuted)", reps=3, seed=k))
    for key in ("gain_own", "gain_family"):
        v = np.array([x[key] for x in nu]); r[key + "_null"] = float(v.mean()); r[key + "_null_sd"] = float(v.std()); r[key + "_excess"] = r[key] - float(v.mean())
    print(f"==> {name:28s} EXCESS over page-label null: own {r['gain_own_excess']:+.3f} (null sd {r['gain_own_null_sd']:.3f})   family {r['gain_family_excess']:+.3f} (null sd {r['gain_family_null_sd']:.3f})", flush=True)
    return r
def blocks(words, sizes, pagelens):
    out, i, pg = [], 0, 0
    for s in range(4):
        j = 0
        while j < sizes[s]:
            n = min(pagelens[pg % len(pagelens)], sizes[s] - j); out += [(w, s, pg) for w in words[i + j:i + j + n]]; j += n; pg += 1
        i += sizes[s]
    return out
if __name__ == "__main__":
    own = json.load(open(R / "data/ocr/own_transcription.json")); P = json.load(open(R / "site/data/pages.json")); sec = {"%03d" % p["i"]: p.get("section") for p in P}
    toks, pl = [], []
    for k in sorted(own):
        w = [x for _, t in own[k] for x in t.split() if x and "?" not in x]
        if len(w) >= 60 and sum(x.endswith("edy") for x in w) / len(w) >= 0.05 and sec.get(k) in SEC: toks += [(x, SEC.index(sec[k]), k) for x in w]; pl.append(len(w))
    enc = CL.enc_pages([[t for t, _, _ in toks]])[0]; toks = [(e, s, p) for e, (_, s, p) in zip(enc, toks)]; sizes = Counter(s for _, s, _ in toks)
    OUT = {"VMS B": with_null(toks, "VMS own OCR, B pages")}
    import multilang_stats as M, shootout as SH
    C = M.corpora(10 ** 9); tot = sum(sizes.values())
    for k in ["Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Latin (Descartes+Pliny)", "English (KJV)", "Italian (Dante)", "Middle High German (gmh)"]:
        OUT[k] = with_null(blocks([x for x in C[k] if x][:tot], sizes, pl), k[:30])
    G = CL.enc_pages([[w for s_ in range(3) for v in SH.GENS["G2 self-citation"](s_).values() for l in v for w in l]])[0]
    OUT["G2"] = with_null(blocks(G, sizes, pl), "G2 self-citation (no sections)")
    json.dump(OUT, open(R / f"data/out_b_rare_lopo_win{WIN}.json", "w"), indent=1)
