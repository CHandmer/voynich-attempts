"""Blind view for locating pharma items: canvas region (x fractions a..b) with EVERY own-OCR text box painted solid grey; short fragments (<= 2 words,
label candidates) carry their box id. No transcription text is shown. Usage: canvas a b out.png"""
import sys, json, glob, pathlib
from PIL import Image, ImageDraw, ImageFont
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; Image.MAX_IMAGE_PIXELS = None
own = json.load(open(D / "ocr/own_transcription.json")); meta = json.load(open(D / "ocr/frags/_meta.json"))
i, a, b = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
im = Image.open(glob.glob(str(D / f"scans/{i:03d}_*.jpg"))[0]).convert("RGB"); W, H = im.size; x0, x1 = int(a * W), int(b * W)
cr = im.crop((x0, 0, x1, H)); s = min(1800 / cr.size[0], 1800 / H); cr = cr.resize((int(cr.size[0] * s), int(H * s))); d = ImageDraw.Draw(cr)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
for fid, t in own.get(f"{i:03d}", []):
    k = f"{i:03d}_{fid}"
    if k not in meta: continue
    bb = meta[k]["bbox"]
    if bb[2] < x0 or bb[0] > x1: continue
    q = [(bb[0] - x0) * s, bb[1] * s, (bb[2] - x0) * s, bb[3] * s]; d.rectangle(q, fill=(150, 150, 150))
    if len(t.split()) <= 2: d.text((q[0] + 2, q[1]), str(int(fid)), fill=(200, 0, 0), font=font)
rot = D / f"ocr/rotated/{i:03d}.json"
if rot.exists():   # amendment 3: v3 faint/rotated reader boxes, painted the same way, ids r<n>
    for n, r in enumerate(json.load(open(rot))):
        bb = r["bbox"]
        if bb[2] < x0 or bb[0] > x1: continue
        q = [(bb[0] - x0) * s, bb[1] * s, (bb[2] - x0) * s, bb[3] * s]; d.rectangle(q, fill=(120, 120, 170)); d.text((q[0] + 2, q[1]), f"r{n}", fill=(0, 0, 200), font=font)
cr.save(sys.argv[4])
