"""Pre-registered 2026-11-21 (NOTES): herbal pages with similar plants vs shared rare words (exact or 1 edit). -> data/out_herbal_rare_share.json"""
import os, sys, json, pathlib, numpy as np
os.environ["TP_SECTION"] = "herbal"
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
from collections import Counter
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import text_plant_core as TP
from genre_wordorder import OWN
words, SI, far, strata, n, sc, XI = TP.words, TP.SI, TP.far, TP.strata, TP.n, TP.sc, TP.XI
allc = Counter(w for v in OWN.values() for l in v for w in l)
RARE = lambda w: 2 <= allc[w] <= 10 and len(w) >= 4
def SR_matrix(W):
    sets = [sorted({w for w in ws if RARE(w) or w.startswith("§")}) for ws in W]; V = sorted({w for s in sets for w in s}); ix = {w: i for i, w in enumerate(V)}
    N = cdist([v.lstrip("§") for v in V], [v.lstrip("§") for v in V], scorer=Levenshtein.distance, score_cutoff=1, workers=16, dtype=np.int32) <= 1
    B = np.zeros((len(W), len(V)), np.float32)
    for r, s in enumerate(sets): B[r, [ix[w] for w in s]] = 1
    reach = (B @ N.astype(np.float32)) > 0; cnt = B @ reach.T.astype(np.float32); cnt = (cnt + cnt.T) / 2
    nr = B.sum(1); return cnt / np.sqrt(np.outer(nr, nr) + 1e-9), sets
def r_of(ST, SIm): return float(np.corrcoef(ST[far], SIm[far])[0, 1])
def test(ST, nperm=5000, seed=0):
    rng = np.random.default_rng(seed); real = r_of(ST, SI); nul = np.empty(nperm)
    for b in range(nperm):
        p = np.arange(n)
        for g in strata: p[g] = rng.permutation(g)
        nul[b] = r_of(ST, SI[np.ix_(p, p)])
    return real, float((1 + (nul >= real).sum()) / (1 + nperm)), float(nul.mean()), float(nul.std())
if __name__ == "__main__":
    ST, sets = SR_matrix(words); out = dict(n_pages=n, n_far=int(far.sum()), rare_per_page=float(np.mean([len(s) for s in sets])))
    out["primary"] = test(ST); print(f"{n} pages, {int(far.sum())} far pairs, {out['rare_per_page']:.1f} rare types/page; r = {out['primary'][0]:.3f}, p = {out['primary'][1]:.4f}, null {out['primary'][2]:.3f} ± {out['primary'][3]:.3f}", flush=True)
    from sklearn.cluster import KMeans
    herbal_pages = set(sc); pool = sorted({w for k, v in OWN.items() if k not in herbal_pages for l in v for w in l if RARE(w)})
    ALPH = "acdeghiklmnopqrsty"; power = {}
    for k in (1, 2, 3):
        hits = []
        for rep in range(20):
            rng = np.random.default_rng(200 + rep); W = [list(ws) for ws in words]
            for g in strata:
                perm = rng.permutation(g); W2 = [W[j] for j in perm]
                for a, j in zip(g, range(len(g))): W[a] = W2[j]
            cl = KMeans(35, n_init=2, random_state=rep).fit_predict(XI); name = {c: str(rng.choice(pool)) for c in range(35)}
            for i in range(n):
                for _ in range(k):
                    w = name[cl[i]]
                    if rng.random() < 0.3:
                        j = rng.integers(len(w)); w = w[:j] + ALPH[rng.integers(len(ALPH))] + w[j + 1:]
                    W[i].append("§" + w)
            ST2, _ = SR_matrix(W); hits.append(test(ST2, 500, seed=rep)[1] < 0.01)
        power[k] = float(np.mean(hits)); print(f"clean power, name x{k} per page (30% respelled): {power[k]:.2f}", flush=True)
    out["power"] = power
    m = far & True; idx = np.argwhere(m); top = sorted(idx.tolist(), key=lambda ab: -SI[ab[0], ab[1]])[:15]
    out["top_pairs"] = []
    for a, b in top:
        sh = sorted({x for x in sets[a] for y in sets[b] if Levenshtein.distance(x, y) <= 1})
        out["top_pairs"].append(dict(a=TP.pages[int(sc[a])]["label"], b=TP.pages[int(sc[b])]["label"], img=float(SI[a, b]), SR=float(ST[a, b]), shared=sh))
        print(f"  {TP.pages[int(sc[a])]['label']:>6s} ~ {TP.pages[int(sc[b])]['label']:<6s} image {SI[a, b]:.3f} SR {ST[a, b]:.3f} shared: {sh[:10]}")
    json.dump(out, open(D / "out_herbal_rare_share.json", "w"), indent=1)
