"""Pharma label crops -> DINOv2 top-5 herbal candidates -> contact sheets for blind (image-only) accept/reject.
Labels: own-OCR fragments on pharma canvases with 1-2 words, not on a paragraph row, at least one word >= 4 glyphs. Crop: square of side 5x label
height (min 350 px), label at top-centre (top edge 0.5 label heights above the label). Retrieval: mean-centred features, CSLS (k=10) to remove hubs. Sheets show NO transcription text, only a numeric item id.
-> data/pharma/items.json, data/pharma/crops/*.png, data/pharma/sheets/sheet_XX.jpg"""
import json, re, glob, pathlib, sys, numpy as np, torch, timm
from PIL import Image, ImageDraw
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUT = D / "pharma"; (OUT / "crops").mkdir(parents=True, exist_ok=True); (OUT / "sheets").mkdir(exist_ok=True)
Image.MAX_IMAGE_PIXELS = None
own = json.load(open(D / "ocr/own_transcription.json")); meta = json.load(open(D / "ocr/frags/_meta.json"))
P = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
items = []
for i in sorted(i for i, p in P.items() if p.get("section") == "pharmaceutical"):
    rows = [(fid, t, meta[f"{i:03d}_{fid}"]["bbox"]) for fid, t in own.get(f"{i:03d}", []) if f"{i:03d}_{fid}" in meta]
    para = [b for _, t, b in rows if len(t.split()) >= 4]
    sc = Image.open(glob.glob(str(D / f"scans/{i:03d}_*.jpg"))[0]).convert("RGB"); W, H = sc.size
    for fid, t, b in rows:
        ws = [w for w in re.split(r"[.\s,]+", t) if w and "?" not in w]
        if not 1 <= len(ws) <= 2 or max(len(w) for w in ws) < 4: continue
        cy = (b[1] + b[3]) / 2
        if any(p[1] < cy < p[3] and min(b[2], p[2]) - max(b[0], p[0]) > -0.5 * (b[3] - b[1]) for p in para): continue
        lh = b[3] - b[1]; side = max(5 * lh, 350); cx = (b[0] + b[2]) / 2; top = b[1] - 0.5 * lh
        box = [int(max(0, cx - side / 2)), int(max(0, top)), int(min(W, cx + side / 2)), int(min(H, top + side))]
        n = len(items); sc.crop(box).save(OUT / f"crops/{n:03d}.png")
        items.append(dict(id=n, scan=i, fid=fid, words=ws, crop=box))
print("items", len(items))
m = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).cuda().eval()
cfg = timm.data.resolve_data_config({}, model=m); cfg["crop_pct"] = 1.0; tf = timm.data.create_transform(**cfg)
F = []
with torch.no_grad():
    for it in items:
        im = Image.open(OUT / f"crops/{it['id']:03d}.png").convert("RGB")
        F.append(m(torch.stack([tf(im), tf(im.transpose(Image.FLIP_LEFT_RIGHT))]).cuda()).mean(0).cpu().numpy())
X = np.array(F); X /= np.linalg.norm(X, axis=1, keepdims=True)
z = np.load(D / "img/embed_plants_dino.npz"); names = list(z["names"]); Y = z["feats"]
herb = {n for n in names if P.get(int(n[:3]), {}).get("section") == "herbal"}
idx = [k for k, n in enumerate(names) if n in herb]; Yh = Y[idx]
Xc = X - X.mean(0); Xc /= np.linalg.norm(Xc, axis=1, keepdims=True); Yc = Yh - Yh.mean(0); Yc /= np.linalg.norm(Yc, axis=1, keepdims=True)
C = Xc @ Yc.T; rx = np.sort(C, 1)[:, -10:].mean(1); ry = np.sort(C, 0)[-10:, :].mean(0); S = 2 * C - rx[:, None] - ry[None, :]
for it, s in zip(items, S):
    o = np.argsort(-s)[:5]; it["cands"] = [names[idx[k]] for k in o]; it["sims"] = [round(float(s[k]), 3) for k in o]
json.dump(items, open(OUT / "items.json", "w"), indent=1)
# sheets: 3 items per sheet; each row = crop + 5 candidates (numbered 1-5), no text
TH = 300
for sh in range(0, len(items), 3):
    rows = items[sh:sh + 3]; im = Image.new("RGB", (6 * (TH + 8), len(rows) * (TH + 24)), (255, 255, 255)); d = ImageDraw.Draw(im)
    for r, it in enumerate(rows):
        tiles = [Image.open(OUT / f"crops/{it['id']:03d}.png")] + [Image.open(D / f"img/drawings/{c}_U.png") for c in it["cands"]]
        for c, t in enumerate(tiles):
            t = t.convert("RGB"); t.thumbnail((TH, TH)); x = c * (TH + 8); y = r * (TH + 24) + 20
            im.paste(t, (x, y)); d.text((x + 2, y - 16), f"item {it['id']}" if c == 0 else f"{c}", fill=(200, 0, 0) if c == 0 else (0, 0, 180))
    im.save(OUT / f"sheets/sheet_{sh // 3:02d}.jpg", quality=85)
print("sheets", (len(items) + 2) // 3)
