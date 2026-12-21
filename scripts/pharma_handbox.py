"""Pre-registered amendment 4 (NOTES 2026-11-23): read hand-placed pharma label boxes with our own v1 recognizer.
Modes: validate (20 existing own-OCR label boxes, gate >= 50% exact) | grid <canvas> <a> <b> <out.png> (blind view + coordinate grid) | read (handboxes.json)."""
import sys, json, glob, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; Image.MAX_IMAGE_PIXELS = None
CANV = [160, 161, 162, 163, 174, 175, 176, 177, 178, 179, 180, 181]
def scan(ci): return Image.open(glob.glob(str(D / f"scans/{ci:03d}_*.jpg"))[0]).convert("RGB")
_M = None
def reader():
    global _M
    if _M is None:
        from kraken.tasks import RecognitionTaskModel
        from kraken.configs import RecognitionInferenceConfig
        _M = (RecognitionTaskModel.load_model(str(D / "ocr/models/v1/best_0.9517.safetensors")), RecognitionInferenceConfig(accelerator="gpu", device=[0]))
    return _M
def read_boxes(im, boxes):
    """amendment 5: grayscale rectangular crops, read with `kraken ocr -s` (the main pipeline's call)."""
    import subprocess, tempfile, os
    g = im.convert("L"); tmp = pathlib.Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); args = []
    for n, bb in enumerate(boxes):
        g.crop(tuple(int(v) for v in bb)).save(tmp / f"b{n}.png"); args += ["-i", str(tmp / f"b{n}.png"), str(tmp / f"b{n}.txt")]
    subprocess.run([str(R / ".venv/bin/kraken"), "-d", "cuda:0", *args, "ocr", "-s", "-m", str(D / "ocr/models/v1/best_0.9517.safetensors"), "-B", "32"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return [" ".join(open(tmp / f"b{n}.txt").read().split()) for n in range(len(boxes))]
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "validate":
        own = json.load(open(D / "ocr/own_transcription.json")); meta = json.load(open(D / "ocr/frags/_meta.json")); items = []
        for ci in CANV:
            for fid, t in own.get(f"{ci:03d}", []):
                k = f"{ci:03d}_{fid}"
                if k in meta and 1 <= len(t.split()) <= 2: items.append((ci, k, meta[k]["bbox"], t))
        items = items[:: max(1, len(items) // 20)][:20]; hits = 0; rows = []
        for ci in sorted({i[0] for i in items}):
            sub = [i for i in items if i[0] == ci]; got = read_boxes(scan(ci), [i[2] for i in sub])
            for (c, k, bb, t), g in zip(sub, got): hits += g == t; rows.append((k, t, g))
        for r in rows: print(r)
        share = hits / len(rows); print(f"exact {hits}/{len(rows)} = {share:.2f} -> {'PASS' if share >= 0.5 else 'FAIL (amendment 4 void)'}")
        json.dump(dict(rows=rows, share=share, passed=share >= 0.5), open(D / "pharma/handbox_validation.json", "w"), indent=1)
    elif mode == "grid":
        ci, a, b, out = int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
        import subprocess; subprocess.run([sys.executable, str(R / "scripts/pharma_blind.py"), str(ci), str(a), str(b), out], check=True)
        im = Image.open(out); full = scan(ci); W, H = full.size; x0 = int(a * W); s = im.size[1] / H; d = ImageDraw.Draw(im)
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        for X in range(0, W, 200):
            if X < x0 or X > int(b * W): continue
            xx = (X - x0) * s; d.line([(xx, 0), (xx, im.size[1])], fill=(0, 160, 255) if X % 1000 else (255, 0, 255), width=1); d.text((xx + 2, 2), str(X), fill=(0, 0, 255), font=font)
        for Y in range(0, H, 200):
            yy = Y * s; d.line([(0, yy), (im.size[0], yy)], fill=(0, 160, 255) if Y % 1000 else (255, 0, 255), width=1); d.text((2, yy + 2), str(Y), fill=(0, 0, 255), font=font)
        im.save(out)
    elif mode == "zoom":                      # zoom <canvas> x0 y0 x1 y1 out.png : full-res region, all OCR boxes painted, 100 px grid
        ci, X0, Y0, X1, Y1, out = int(sys.argv[2]), *map(int, sys.argv[3:7]), sys.argv[7]
        im = scan(ci); d = ImageDraw.Draw(im); own = json.load(open(D / "ocr/own_transcription.json")); meta = json.load(open(D / "ocr/frags/_meta.json"))
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
        for fid, t in own.get(f"{ci:03d}", []):
            k = f"{ci:03d}_{fid}"
            if k in meta: bb = meta[k]["bbox"]; d.rectangle(bb, fill=(150, 150, 150)); d.text((bb[0] + 2, bb[1]), str(int(fid)), fill=(200, 0, 0), font=font)
        rot = D / f"ocr/rotated/{ci:03d}.json"
        if rot.exists():
            for n, r in enumerate(json.load(open(rot))): d.rectangle(r["bbox"], fill=(120, 120, 170)); d.text((r["bbox"][0] + 2, r["bbox"][1]), f"r{n}", fill=(0, 0, 200), font=font)
        for X in range(X0 - X0 % 100, X1, 100): d.line([(X, Y0), (X, Y1)], fill=(0, 160, 255), width=1); d.text((X + 2, Y0 + 2), str(X), fill=(0, 0, 255), font=font)
        for Y in range(Y0 - Y0 % 100, Y1, 100): d.line([(X0, Y), (X1, Y)], fill=(0, 160, 255), width=1); d.text((X0 + 2, Y + 2), str(Y), fill=(0, 0, 255), font=font)
        cr = im.crop((X0, Y0, X1, Y1)); s = min(1.0, 1800 / cr.size[0]); cr.resize((int(cr.size[0] * s), int(cr.size[1] * s))).save(out)
    elif mode == "read":
        hb = json.load(open(D / "pharma/handboxes.json")); out = {}
        for ci in sorted({v["canvas"] for v in hb.values() if v.get("bbox")}):
            ks = [k for k, v in hb.items() if v.get("canvas") == ci and v.get("bbox")]; got = read_boxes(scan(ci), [hb[k]["bbox"] for k in ks])
            for k, g in zip(ks, got): out[k] = g
        print(out); json.dump(out, open(D / "pharma/handbox_text.json", "w"), indent=1)
