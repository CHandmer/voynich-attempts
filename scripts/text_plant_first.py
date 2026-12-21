"""Pre-registered (NOTES.md 2026-11-19): first word of a herbal page vs its plant. -> data/out_text_plant_first.json"""
import os, sys, json, pathlib, numpy as np
os.environ.setdefault("TP_SECTION", "herbal")
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
src = open(R / "scripts/text_plant.py").read(); src = src[: src.index("ST = tfidf(words)")]
src = src.replace("pathlib.Path(__file__).resolve().parents[1]", f'pathlib.Path("{R}")'); exec(src)
from rapidfuzz.distance import Levenshtein
from sklearn.cluster import KMeans
meta = json.load(open(D / "ocr/frags/_meta.json")); own = json.load(open(D / "ocr/own_transcription.json"))
def rows_of(s):
    fr = [(meta[f"{s}_{fid}"]["bbox"], fid, t) for fid, t in own[s] if f"{s}_{fid}" in meta]
    fr = sorted(fr, key=lambda r: (r[0][1] + r[0][3]) / 2); hmed = sorted(b[3] - b[1] for b, _, _ in fr)[len(fr) // 2]; rows = []
    for r in fr:
        c = (r[0][1] + r[0][3]) / 2
        if rows and abs(c - rows[-1][0]) <= 0.5 * hmed: rows[-1][1].append(r); rows[-1][0] = sum((b[1] + b[3]) / 2 for b, _, _ in rows[-1][1]) / len(rows[-1][1])
        else: rows.append([c, [r]])
    return [[w for _, _, t in sorted(rr, key=lambda r: r[0][0]) for w in t.split() if "?" not in w] for _, rr in rows]
first, fline = [], []
for s in sc:
    rw = [r for r in rows_of(s) if len(r) >= 2]; ws = [w for w in (rw[0] if rw else []) if len(w) >= 3]
    first.append(ws[0] if ws else ""); fline.append(rw[0] if rw else [])
first = np.array(first); print(n, "pages; sample first words:", list(first[:15]), flush=True)
sim = lambda A: 1 - np.array([[Levenshtein.normalized_distance(a, b) for b in A] for a in A])
out = dict(n=n, first_words=dict(zip(sc, first.tolist())))
out["primary"] = test(sim(first), SI, far); print("PRIMARY first word r, p, null, sd:", out["primary"], flush=True)
out["first_line_tfidf"] = test(tfidf(fline), SI, far, 2000); print("first line tfidf:", out["first_line_tfidf"], flush=True)
g = np.array([w[0] if w else "" for w in first]); out["first_glyph"] = test((g[:, None] == g[None, :]).astype(float), SI, far, 2000); print("first glyph:", out["first_glyph"], flush=True)
vocab = sorted(set(first.tolist()) - {""}); power = {}
for q in (0.3, 0.5, 1.0):
    hits = []
    for rep in range(20):
        rng = np.random.default_rng(300 + rep); perm = np.arange(n)
        for gs in strata: perm[gs] = rng.permutation(gs)
        base = first[perm].copy(); cl = KMeans(35, n_init=2, random_state=rep).fit_predict(XI); cw = {c: rng.choice(vocab) for c in range(35)}
        noisy = lambda w: "".join(rng.choice(list("acdehiklnoqrsty")) if rng.random() < 0.2 else ch for ch in w)
        F2 = np.array([noisy(cw[cl[i]]) if rng.random() < q else base[i] for i in range(n)])
        hits.append(test(sim(F2), SI, far, 500, seed=rep)[1] < 0.01)
    power[str(q)] = float(np.mean(hits)); print("clean power q", q, power[str(q)], flush=True)
out["power_clean"] = power; p = out["primary"][1]
out["verdict"] = ("not powered" if power["0.5"] < 0.8 else "first word tracks plant" if p < 0.01 else "no detectable naming signal at the page start" if p >= 0.05 else "inconclusive")
print("verdict:", out["verdict"]); json.dump(out, open(D / "out_text_plant_first.json", "w"), indent=1)
