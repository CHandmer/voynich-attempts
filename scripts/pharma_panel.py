"""Render part of a pharma canvas (x fractions a..b) at ~1500 px wide with own-OCR short fragments boxed and numbered (no text). Usage: canvas a b"""
import sys, json, glob, pathlib
from PIL import Image, ImageDraw
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; Image.MAX_IMAGE_PIXELS = None
own = json.load(open(D / "ocr/own_transcription.json")); meta = json.load(open(D / "ocr/frags/_meta.json"))
i, a, b = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
im = Image.open(glob.glob(str(D / f"scans/{i:03d}_*.jpg"))[0]).convert("RGB"); W, H = im.size; x0, x1 = int(a * W), int(b * W)
cr = im.crop((x0, 0, x1, H)); s = min(1500 / cr.size[0], 1500 / H); cr = cr.resize((int(cr.size[0] * s), int(H * s))); d = ImageDraw.Draw(cr)
for fid, t in own.get(f"{i:03d}", []):
    k = f"{i:03d}_{fid}"
    if k not in meta or len(t.split()) > 2: continue
    bb = meta[k]["bbox"]
    if bb[2] < x0 or bb[0] > x1: continue
    q = [(bb[0] - x0) * s, bb[1] * s, (bb[2] - x0) * s, bb[3] * s]; d.rectangle(q, outline=(230, 0, 0), width=2); d.text((q[0], q[3] + 1), str(int(fid)), fill=(230, 0, 0))
cr.save(sys.argv[4] if len(sys.argv) > 4 else f"/tmp/out.png")
