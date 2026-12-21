"""Own image analysis, step 3: cluster the text-masked page embeddings (no transliteration section codes).
PCA(50) on L2-normalised ConvNeXt features, agglomerative (Ward) clustering, k = 8. Contact sheet per cluster from the
masked scans. -> data/img/page_clusters.json, data/img/sheets/pages_k*.jpg"""
import json, pathlib
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
z = np.load(D / "img/embed_pages2.npz"); names = list(z["names"]); X = z["feats"]; X = X / np.linalg.norm(X, axis=1, keepdims=True)
Y = PCA(50, random_state=0).fit_transform(X)
lab = AgglomerativeClustering(n_clusters=8, linkage="ward").fit_predict(Y)
(D / "img/sheets").mkdir(parents=True, exist_ok=True); out = {}
for c in range(8):
    mem = [n for n, l in zip(names, lab) if l == c]; out[c] = mem
    th = 150; cols = 12; rows = (len(mem) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * th, rows * th), (40, 40, 40))
    for i, n in enumerate(mem):
        im = Image.open(D / f"img/masked/{n}.jpg"); im.thumbnail((th, th)); sheet.paste(im, ((i % cols) * th, (i // cols) * th))
    sheet.save(D / f"img/sheets/pages_k{c}.jpg", quality=85)
    print(c, len(mem), " ".join(mem[:14]), "..." if len(mem) > 14 else "")
json.dump({str(k): v for k, v in out.items()}, open(D / "img/page_clusters.json", "w"), indent=1)
