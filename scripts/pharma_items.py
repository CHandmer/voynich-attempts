"""Pharma items: segment drawings on the text-masked pharmaceutical canvases (1024 px), find label fragments (own OCR, <= 2 words, not on a
paragraph row), assign each label to the nearest drawing component. Overlay sheets for checking by eye. -> data/pharma/items.json, overlays"""
import json, re, glob, pathlib, sys, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUT = D / "pharma"; OUT.mkdir(exist_ok=True)
Image.MAX_IMAGE_PIXELS = None
own = json.load(open(D / "ocr/own_transcription.json")); meta = json.load(open(D / "ocr/frags/_meta.json"))
P = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
PH = [i for i, p in P.items() if p.get("section") == "pharmaceutical"]
def geom(i):
    W, H = P[i]["w"], P[i]["h"]; s = 1024 / max(W, H); return s, (1024 - int(W * s)) // 2, (1024 - int(H * s)) // 2
items = []
for i in PH:
    stem = pathlib.Path(glob.glob(str(D / f"img/masked/{i:03d}_*.jpg"))[0]).stem
    a = np.asarray(Image.open(D / f"img/masked/{stem}.jpg").convert("RGB"), float)
    g = a.mean(2); bg = ndi.median_filter(g, 41); sat = a.max(2) - a.min(2); bsat = ndi.median_filter(sat, 41)
    ink = ((bg - g) > 28) | ((sat - bsat) > 35)
    page = g > 60                                      # exclude the black surround
    ink &= ndi.binary_erosion(page, iterations=12)
    ink = ndi.binary_opening(ink, iterations=1); m = ndi.binary_dilation(ink, iterations=7)
    lab, n = ndi.label(m); objs = []
    for k, sl in enumerate(ndi.find_objects(lab), 1):
        area = (lab[sl] == k).sum()
        if area < 600: continue
        objs.append(dict(k=k, box=[sl[1].start, sl[0].start, sl[1].stop, sl[0].stop], area=int(area)))
    s, ox, oy = geom(i)
    rows = [(fid, t, meta[f"{i:03d}_{fid}"]["bbox"]) for fid, t in own.get(f"{i:03d}", []) if f"{i:03d}_{fid}" in meta]
    para = [b for _, t, b in rows if len(t.split()) >= 4]
    labs = []
    for fid, t, b in rows:
        ws = [w for w in re.split(r"[.\s,]+", t) if w and "?" not in w]
        if not 1 <= len(ws) <= 2: continue
        cy = (b[1] + b[3]) / 2
        if any(p[1] < cy < p[3] and min(b[2], p[2]) - max(b[0], p[0]) > -0.5 * (b[3] - b[1]) for p in para): continue    # sits in a paragraph row
        bb = [b[0] * s + ox, b[1] * s + oy, b[2] * s + ox, b[3] * s + oy]
        def dist(o):
            x0, y0, x1, y1 = o["box"]; dx = max(x0 - bb[2], bb[0] - x1, 0); dy = max(y0 - bb[3], bb[1] - y1, 0); return (dx * dx + dy * dy) ** 0.5
        best = min(objs, key=dist) if objs else None
        if best is None or dist(best) > 40: continue
        labs.append(dict(scan=i, fid=fid, words=ws, lbox=bb, obj=best["k"], obox=best["box"], d=round(dist(best), 1)))
    items += labs
    im = Image.fromarray(a.astype(np.uint8)); d = ImageDraw.Draw(im)
    for o in objs: d.rectangle(o["box"], outline=(0, 160, 0), width=2); d.text((o["box"][0] + 2, o["box"][1] + 2), str(o["k"]), fill=(0, 120, 0))
    for l in labs: d.rectangle(l["lbox"], outline=(220, 0, 0), width=2); d.text((l["lbox"][0], l["lbox"][3] + 1), f"{l['fid']}->{l['obj']}", fill=(220, 0, 0))
    im.save(OUT / f"overlay_{i:03d}.png")
    print(i, P[i]["label"], "objects", len(objs), "labels", len(labs))
json.dump(items, open(OUT / "items_auto.json", "w"), indent=1)
