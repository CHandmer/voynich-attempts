"""Own image analysis, step 4: plant similarity from the union drawing crops of pages in the image-derived plant clusters
(page clusters 0, 4, 6 of img_page_clusters.py). Cosine similarity of ConvNeXt-L features of colour-normalised crops.
Null for 'unusually similar': each page's nearest-neighbour similarity vs the distribution of all pairwise similarities;
also mutual nearest neighbours. Contact sheets of the top pairs. -> data/img/plant_pairs.json, data/img/sheets/plant_pairs_*.jpg"""
import json, re, pathlib
import numpy as np
from PIL import Image, ImageDraw
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
c = json.load(open(D / "img/page_clusters.json")); plant_pages = set(c["0"] + c["4"] + c["6"])
z = np.load(D / "img/embed_drawings.npz"); sc = list(z["scan"]); k = z["k"]; X = z["feats"]
idx = [i for i, (s, kk) in enumerate(zip(sc, k)) if s in plant_pages and kk == -1]
X = X[idx]; X = X / np.linalg.norm(X, axis=1, keepdims=True); names = [sc[i] for i in idx]; n = len(names)
S = X @ X.T; np.fill_diagonal(S, -1); nn = S.argmax(1); nns = S.max(1)
allp = S[np.triu_indices(n, 1)]; thr99 = np.percentile(allp, 99.9)
mutual = sorted({tuple(sorted((i, int(nn[i])))) for i in range(n) if nn[nn[i]] == i}, key=lambda p: -S[p])
pairs = sorted({tuple(sorted((i, int(nn[i])))) for i in range(n)}, key=lambda p: -S[p])
res = dict(n_pages=n, pair_sim_median=float(np.median(allp)), pair_sim_p999=float(thr99),
           mutual=[(names[a], names[b], float(S[a, b])) for a, b in mutual], above_p999=[(names[a], names[b], float(S[a, b])) for a, b in pairs if S[a, b] >= thr99])
json.dump(res, open(D / "img/plant_pairs.json", "w"), indent=1)
print(n, "plant pages; median pair sim", round(res["pair_sim_median"], 3), "99.9th pct", round(thr99, 3), "| mutual NN pairs", len(mutual), "| NN pairs above 99.9th pct", len(res["above_p999"]))
def sheet(pl, fn, th=200):
    W = Image.new("RGB", (4 * (2 * th + 8), ((len(pl) + 3) // 4) * (th + 20)), (30, 30, 30)); d = ImageDraw.Draw(W)
    for i, (a, b, sim) in enumerate(pl):
        x0 = (i % 4) * (2 * th + 8); y0 = (i // 4) * (th + 20)
        for j, nm in enumerate((a, b)):
            W.paste(Image.open(D / f"img/drawings/{nm}_U.png").resize((th, th)), (x0 + j * th, y0 + 18))
        d.text((x0 + 4, y0 + 2), f"{a.split('_',1)[1]} ~ {b.split('_',1)[1]}  {sim:.3f}", fill=(255, 255, 255))
    W.save(D / f"img/sheets/{fn}", quality=88)
sheet(res["mutual"][:16], "plant_pairs_top16.jpg"); print(res["mutual"][:16])
