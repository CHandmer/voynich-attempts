"""Gridded 1024-px views of pharma canvases with own-OCR label fragments (<= 2 words) boxed and numbered, for hand-marking plant boxes."""
import json, re, glob, pathlib, numpy as np
from PIL import Image, ImageDraw, ImageFont
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUT = D / "pharma"; Image.MAX_IMAGE_PIXELS = None
own = json.load(open(D / "ocr/own_transcription.json")); meta = json.load(open(D / "ocr/frags/_meta.json"))
P = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
F = ImageFont.load_default()
for i in [i for i, p in P.items() if p.get("section") == "pharmaceutical"]:
    W, H = P[i]["w"], P[i]["h"]; s = 1024 / max(W, H); ox, oy = (1024 - int(W * s)) // 2, (1024 - int(H * s)) // 2
    sc = Image.open(glob.glob(str(D / f"scans/{i:03d}_*.jpg"))[0]).convert("RGB").resize((int(W * s), int(H * s)), Image.LANCZOS)
    im = Image.new("RGB", (1024, 1024), (40, 40, 40)); im.paste(sc, (ox, oy)); d = ImageDraw.Draw(im, "RGBA")
    for x in range(0, 1024, 50): d.line((x, 0, x, 1023), fill=(0, 0, 255, 70 if x % 100 else 130)); d.text((x + 1, 1), str(x), fill=(0, 0, 255))
    for y in range(0, 1024, 50): d.line((0, y, 1023, y), fill=(0, 0, 255, 70 if y % 100 else 130)); d.text((1, y + 1), str(y), fill=(0, 0, 255))
    for fid, t in own.get(f"{i:03d}", []):
        k = f"{i:03d}_{fid}"
        if k not in meta or len(t.split()) > 2: continue
        b = meta[k]["bbox"]; bb = [b[0] * s + ox, b[1] * s + oy, b[2] * s + ox, b[3] * s + oy]
        d.rectangle(bb, outline=(230, 0, 0, 220), width=2); d.text((bb[0], bb[3]), str(int(fid)), fill=(230, 0, 0))
    im.save(OUT / f"grid_{i:03d}.png")
