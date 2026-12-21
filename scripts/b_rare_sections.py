"""Pre-registered 2026-11-21 (NOTES): rare Currier-B words vs sections, family-swap null. -> data/out_b_rare_sections.json"""
import sys, json, math, pathlib, random, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import colocality as CL
SEC = ["herbal", "biological", "stars/recipes", "text only"]
def setup(tokens):
    """tokens: list of (type, section_index). Returns arrays and neighbour lists."""
    cnt = Counter(t for t, _ in tokens); types = sorted(cnt); tid = {t: i for i, t in enumerate(types)}
    rare = np.array([5 <= cnt[t] <= 14 for t in types])
    d = cdist([t for t in types if 5 <= cnt[t] <= 14], types, scorer=Levenshtein.distance, score_cutoff=1, workers=8)
    rare_ids = np.where(rare)[0]; nb = {}
    for r, i in enumerate(rare_ids):
        js = [j for j in np.where(d[r] == 1)[0]]; nb[i] = js
    ty = np.array([tid[t] for t, _ in tokens]); se = np.array([s for _, s in tokens])
    return ty, se, rare, nb, len(types)
def MI(ty, se, rare, nsec):
    m = rare[ty]; t, s = ty[m], se[m]; n = len(t)
    joint = Counter(zip(t.tolist(), s.tolist())); ct = Counter(t.tolist()); cs = Counter(s.tolist())
    return sum(c / n * math.log2(c * n / (ct[a] * cs[b])) for (a, b), c in joint.items())
def fam_null(ty, se, rare, nb, rng):
    ty = ty.copy(); pos = {}
    for k, t in enumerate(ty): pos.setdefault(int(t), []).append(k)
    movable = [t for t, v in nb.items() if v]; nsw = 20 * int(rare[ty].sum())
    w = np.array([len(pos[t]) for t in movable], float); pick = np.random.default_rng(rng.randrange(1 << 30)).choice(len(movable), size=nsw, p=w / w.sum())
    for q in pick:
        t = movable[q]; t2 = rng.choice(nb[t]); a = rng.randrange(len(pos[t])); b = rng.randrange(len(pos[t2]))
        k, k2 = pos[t][a], pos[t2][b]; ty[k], ty[k2] = t2, t; pos[t][a], pos[t2][b] = k2, k
    return ty
def test(tokens, name, nnull=200, seed=0, quiet=False):
    rng = random.Random(seed); ty, se, rare, nb, _ = setup(tokens); S = MI(ty, se, rare, 4)
    null = [MI(fam_null(ty, se, rare, nb, rng), se, rare, 4) for _ in range(nnull)]
    sh = []
    for _ in range(50): s2 = se.copy(); np.random.default_rng(rng.randrange(1 << 30)).shuffle(s2); sh.append(MI(ty, s2, rare, 4))
    X = S - np.mean(null); p = (1 + sum(n >= S for n in null)) / (1 + nnull)
    r = dict(S=S, fam_null=float(np.mean(null)), fam_sd=float(np.std(null)), X=float(X), p=p, tok_null=float(np.mean(sh)), rare_types=int(rare.sum()),
             rare_tokens=int(rare[ty].sum()), rare_with_nb=sum(1 for v in nb.values() if v))
    if not quiet: print(f"{name:28s} rare types {r['rare_types']} (with neighbours {r['rare_with_nb']}), tokens {r['rare_tokens']} | S {S:.3f}  token-shuffle {r['tok_null']:.3f}  family null {r['fam_null']:.3f} ± {r['fam_sd']:.3f}  X {X:+.3f}  p {p:.3f}", flush=True)
    return r
if __name__ == "__main__":
    own = json.load(open(R / "data/ocr/own_transcription.json")); P = json.load(open(R / "site/data/pages.json")); sec = {"%03d" % p["i"]: p.get("section") for p in P}
    toks = []
    for k in sorted(own):
        w = [x for _, t in own[k] for x in t.split() if x and "?" not in x]
        if len(w) >= 60 and sum(x.endswith("edy") for x in w) / len(w) >= 0.05 and sec.get(k) in SEC: toks += [(x, SEC.index(sec[k])) for x in w]
    enc = CL.enc_pages([[t for t, _ in toks]])[0]; toks = [(e, s) for e, (_, s) in zip(enc, toks)]
    OUT = {"VMS B": test(toks, "VMS own OCR, B pages")}
    sizes = Counter(s for _, s in toks)
    # power: plant 10 rare types fully section-specific
    rng = random.Random(5); hits = []
    for rep in range(20):
        tt = [list(x) for x in toks]; cnt = Counter(t for t, _ in tt); rare = [t for t, c in cnt.items() if 5 <= c <= 14]
        for t in rng.sample(rare, 10):
            s0 = rng.randrange(4); idx = [i for i, x in enumerate(tt) if x[0] == t and x[1] != s0]; tgt = [i for i, x in enumerate(tt) if x[1] == s0 and x[0] != t]
            for i in idx: j = rng.choice(tgt); tt[i][0], tt[j][0] = tt[j][0], tt[i][0]
        hits.append(test([tuple(x) for x in tt], "", nnull=100, seed=rep, quiet=True)["p"] < 0.01)
    OUT["power"] = float(np.mean(hits)); print(f"planted power (10 section-specific rare types): {OUT['power']:.2f}", flush=True)
    import multilang_stats as M, shootout as SH
    L = [x for x in M.corpora(10 ** 9)["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"] if x][:sum(sizes.values())]
    lt, i = [], 0
    for s in range(4): lt += [(w, s) for w in L[i:i + sizes[s]]]; i += sizes[s]
    OUT["Latin herbal"] = test(lt, "Latin herbal (4 blocks)")
    G = CL.enc_pages([[w for s_ in range(3) for v in SH.GENS["G2 self-citation"](s_).values() for l in v for w in l]])[0]
    gt, i = [], 0
    for s in range(4): gt += [(w, s) for w in G[i:i + sizes[s]]]; i += sizes[s]
    OUT["G2"] = test(gt, "G2 self-citation (4 blocks)")
    r = OUT["VMS B"]; v = "not powered" if OUT["power"] < 0.8 else "section vocabulary beyond spelling families" if r["p"] < 0.01 else "not detected"
    OUT["verdict"] = v; print("VERDICT:", v)
    json.dump(OUT, open(R / "data/out_b_rare_sections.json", "w"), indent=1)
