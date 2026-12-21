"""DINOv2-L (timm, safetensors weights; self-supervised) features of the plant union crops (data/img/drawings/*_U.png) for the pages used in
img_plant_similarity.py. Also: mutual nearest-neighbour pairs, and how DINOv2 vs ConvNeXt similarity track the earlier blind ratings.
-> data/img/embed_plants_dino.npz, data/img/plant_pairs_dino.json"""
import json, pathlib, numpy as np, torch, timm
from PIL import Image
from scipy.stats import spearmanr
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
c = json.load(open(D / "img/page_clusters.json")); plant = sorted(set(c["0"] + c["4"] + c["6"]))
names = [n for n in plant if (D / f"img/drawings/{n}_U.png").exists()]
m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).cuda().eval()
cfg = timm.data.resolve_data_config({}, model=m); cfg["crop_pct"] = 1.0; tf = timm.data.create_transform(**cfg)
F = []
with torch.no_grad():
    for n in names:
        im = Image.open(D / f"img/drawings/{n}_U.png").convert("RGB")
        x = torch.stack([tf(im), tf(im.transpose(Image.FLIP_LEFT_RIGHT))]).cuda(); F.append(m(x).mean(0).cpu().numpy())   # mirror-averaged (recto/verso)
X = np.array(F); X = X / np.linalg.norm(X, axis=1, keepdims=True); np.savez(D / "img/embed_plants_dino.npz", names=np.array(names), feats=X)
S = X @ X.T; np.fill_diagonal(S, -1); nn = S.argmax(1); ix = {n: i for i, n in enumerate(names)}
mutual = sorted({tuple(sorted((i, int(nn[i])))) for i in range(len(names)) if nn[nn[i]] == i}, key=lambda p: -S[p])
key = json.load(open(D / "img/blind_key.json")); rat = json.load(open(D / "img/blind_ratings.json"))
z = np.load(D / "img/embed_drawings_norm.npz", allow_pickle=True)
ds, sc = [], []
for p, v in key.items():
    if v["a"] in ix and v["b"] in ix: ds.append(S[ix[v["a"]], ix[v["b"]]]); sc.append(rat[p]["score"])
r = spearmanr(ds, sc)
side = lambda n: n.split("_")[1][-1] if n.split("_")[1][-1] in "rv" else "?"
same_side = np.mean([side(names[i]) == side(names[nn[i]]) for i in range(len(names))])
out = dict(n=len(names), mutual=[(names[a], names[b], float(S[a, b])) for a, b in mutual], blind_spearman=[float(r[0]), float(r[1]), len(ds)], nn_same_side=float(same_side))
json.dump(out, open(D / "img/plant_pairs_dino.json", "w"), indent=1)
print(len(names), "pages; mutual pairs", len(mutual), "; DINOv2 sim vs earlier blind scores: Spearman", round(r[0], 3), "p", round(r[1], 4), "n", len(ds), "; NN same side", round(same_side, 3))
for a, b, s in out["mutual"][:16]: print(f"  {a:28s} {b:28s} {s:.3f}")
