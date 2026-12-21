"""Pre-registered (NOTES.md 2026-11-19): does a herbal page's text track its plant? Own-OCR TF-IDF text similarity vs DINOv2 plant-image
similarity on far-apart same-type pages; permutation null within (own type x recto/verso); planted-vocabulary power. -> data/out_text_plant.json"""
import sys, json, re, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
from genre_wordorder import OWN
from minimal_order_types import page_types
from rapidfuzz.distance import Levenshtein
z = np.load(D / "img/embed_plants_dino.npz"); names = list(z["names"]); XI = z["feats"]
pages = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
T, _ = page_types(OWN)
def leaf(i): m = re.match(r"(\d+)", pages[i]["label"]); return int(m[1]) if m else None
import os
SECTION = os.environ.get("TP_SECTION")
keep = [k for k, n in enumerate(names) if (SECTION is None or pages[int(n[:3])].get("section") == SECTION) and n[:3] in OWN and sum(len(l) for l in OWN[n[:3]]) >= 50 and leaf(int(n[:3])) is not None]
names = [names[k] for k in keep]; XI = XI[keep]; n = len(names); sc = [nm[:3] for nm in names]
words = [[w for l in OWN[s] for w in l if len(w) >= 2] for s in sc]
typ = np.array([T[s] for s in sc]); lf = np.array([leaf(int(s)) for s in sc]); side = np.array([pages[int(s)]["label"].strip()[-1:] for s in sc])
def tfidf(W):
    V = sorted({w for ws in W for w in ws}); ix = {w: i for i, w in enumerate(V)}; M = np.zeros((len(W), len(V)))
    for r, ws in enumerate(W):
        for w, c in Counter(ws).items(): M[r, ix[w]] = 1 + np.log(c)
    df = (M > 0).sum(0); M *= np.log(len(W) / df)[None]; M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-12; return M @ M.T
SI = XI @ XI.T
far = (np.abs(lf[:, None] - lf[None, :]) >= 6) & (typ[:, None] == typ[None, :]) & np.triu(np.ones((n, n), bool), 1)
near = (np.abs(lf[:, None] - lf[None, :]).astype(int) >= 1) & (np.abs(lf[:, None] - lf[None, :]) <= 5) & (typ[:, None] == typ[None, :]) & np.triu(np.ones((n, n), bool), 1)
strata = [np.where((typ == t) & (side == s))[0] for t in set(typ) for s in set(side)]
def r_of(ST, SIm, mask): return float(np.corrcoef(ST[mask], SIm[mask])[0, 1])
def test(ST, SIm, mask, nperm=5000, seed=0):
    rng = np.random.default_rng(seed); real = r_of(ST, SIm, mask); nul = np.empty(nperm)
    for b in range(nperm):
        p = np.arange(n)
        for g in strata: p[g] = rng.permutation(g)
        nul[b] = r_of(ST, SIm[np.ix_(p, p)], mask)
    return real, float((nul >= real).mean()), float(nul.mean()), float(nul.std())
ST = tfidf(words); out = dict(n_pages=n, n_far=int(far.sum()), n_near=int(near.sum()), types=dict(Counter(typ.tolist())), sides=dict(Counter(side.tolist())))
out["primary"] = test(ST, SI, far); print(n, "pages;", int(far.sum()), "far pairs; PRIMARY r, p, null mean, sd:", out["primary"], flush=True)
out["near"] = test(ST, SI, near, 2000); print("near pairs (1-5 leaves):", out["near"], int(near.sum()), "pairs", flush=True)
# ConvNeXt (descriptive)
zc = np.load(D / "img/embed_drawings.npz", allow_pickle=True); cn = {s: f for s, k, f in zip(zc["scan"], zc["k"], zc["feats"]) if k == -1}
XC = np.array([cn[nm] for nm in names]); XC /= np.linalg.norm(XC, axis=1, keepdims=True); out["convnext_far"] = test(ST, XC @ XC.T, far, 2000); print("ConvNeXt far:", out["convnext_far"], flush=True)
fw = [w[0] if w else "" for w in words]; SF = 1 - np.array([[Levenshtein.normalized_distance(a, b) for b in fw] for a in fw])
out["first_word_far"] = test(SF, SI, far, 2000); print("first word far:", out["first_word_far"], flush=True)
# planted power
from sklearn.cluster import KMeans
vocab = sorted({w for ws in words for w in ws}); power = {}
for f in (0.005, 0.01, 0.02, 0.05):
    hits = []
    for rep in range(20):
        rng = np.random.default_rng(100 + rep); cl = KMeans(35, n_init=2, random_state=rep).fit_predict(XI); cw = {c: rng.choice(vocab) for c in range(35)}
        W2 = [[cw[cl[i]] if rng.random() < f else w for w in ws] for i, ws in enumerate(words)]
        hits.append(test(tfidf(W2), SI, far, 500, seed=rep)[1] < 0.01)
    power[str(f)] = float(np.mean(hits)); print("power (as pre-registered: planted on the real text) f", f, power[str(f)], flush=True)
# POST-HOC correction (2026-11-19): the pre-registered power planted on top of the real text, so any real text-image association adds to the
# planted one and inflates power. Clean power: first shuffle the page->text assignment within the null strata (destroys any real association),
# then plant by image cluster, then test.
cpower = {}
for f in (0.01, 0.02, 0.05, 0.1):
    hits = []
    for rep in range(20):
        rng = np.random.default_rng(200 + rep); perm = np.arange(n)
        for g in strata: perm[g] = rng.permutation(g)
        base = [words[j] for j in perm]; cl = KMeans(35, n_init=2, random_state=rep).fit_predict(XI); cw = {c: rng.choice(vocab) for c in range(35)}
        W2 = [[cw[cl[i]] if rng.random() < f else w for w in ws] for i, ws in enumerate(base)]
        hits.append(test(tfidf(W2), SI, far, 500, seed=rep)[1] < 0.01)
    cpower[str(f)] = float(np.mean(hits)); print("CLEAN power f", f, cpower[str(f)], flush=True)
out["power"] = power; out["power_clean"] = cpower; p = out["primary"][1]; powered = power["0.02"] >= 0.8
out["verdict_if_gate_passes"] = ("not powered" if not powered else "text tracks plant (far pairs)" if p < 0.01 else "no detectable text-plant link" if p >= 0.05 else "inconclusive")
print("verdict if the gate passes:", out["verdict_if_gate_passes"]); json.dump(out, open(D / ("out_text_plant.json" if SECTION is None else f"out_text_plant_{SECTION}.json"), "w"), indent=1)
