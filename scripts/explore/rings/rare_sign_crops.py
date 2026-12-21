"""Locate paragraph lines on a scan by ink-row peaks and crop the line holding a given ZL line (for the rare single-sign panel).
usage: rare_sign_crops.py probe  -> prints peaks vs P-line counts per page"""
import re, sys, json, pathlib, numpy as np
from PIL import Image
from scipy import ndimage as nd
R = pathlib.Path(__file__).resolve().parents[3]
SCAN = {"f18r": "034_18r.jpg", "f18v": "035_18v.jpg", "f19r": "036_19r.jpg", "f20r": "038_20r.jpg", "f23r": "044_23r.jpg", "f23v": "045_23v.jpg",
        "f25v": "049_25v.jpg", "f26v": "051_26v.jpg", "f38v": "075_38v.jpg", "f45r": "088_45r.jpg", "f76r": "136_76r.jpg", "f104v": "185_104v.jpg", "f105v": "187_105v.jpg"}
def plines(folio):
    out = []
    for line in open(R / "data/raw/ZL3b-n.txt", encoding="utf-8", errors="replace"):
        m = re.match(rf"<{folio}\.(\d+),[@+*=&~]?P\w?>", line)
        if m: out.append(int(m.group(1)))
    return out
def peaks(scan, x0=0.12, x1=0.92, y0=0.03, y1=0.97, sep=None):
    im = Image.open(R / "data/scans" / scan).convert("L"); W, H = im.size; a = np.asarray(im, dtype=np.float32)
    X0, X1, Y0, Y1 = int(x0 * W), int(x1 * W), int(y0 * H), int(y1 * H)
    band = a[Y0:Y1, X0:X1]; bg = np.median(band); ink = (band < bg - 50).sum(1).astype(float); ink = nd.uniform_filter1d(ink, 15)
    s = sep or 22
    pk = [i for i in range(s, len(ink) - s) if ink[i] == ink[i - s:i + s + 1].max() and ink[i] > 0.12 * ink.max()]
    return W, H, [Y0 + p for p in pk]
if __name__ == "__main__":
    for f, s in SCAN.items():
        W, H, pk = peaks(s); print(f, len(plines(f)), "P lines;", len(pk), "peaks", pk[:40])

def panel(out):
    """Rare-sign panel: line strips checked by eye against ZL (2026-12-08). The others in reports/letter_freq.json could not be located reliably this way."""
    from PIL import ImageDraw, ImageFont
    cases = [("f19r", 5, "@243 at line end: 'otchy tchy qoky daiin [@243]'"), ("f20r", 5, "@243 at line end: '... shosaiin [@243]'"),
             ("f19r", 2, "@241 mid-line: '... daiin dyty [@241] cho@242'"), ("f23r", 2, "g at line end, close to the word before: '... okchol dain,[g]'"),
             ("f23r", 3, "g at line end: 'dchar ykor y kaiin daiin cth? [g]'"), ("f18r", 11, "g at line end: 'sotchaiin chokchy chckhol chor [g]' (lower line)")]
    try: font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
    except Exception: font = None
    tiles = []
    for f, ln, lab in cases:
        W, H, pk = peaks(SCAN[f]); pk = [p for p in pk if p > 0.09 * H]; k = plines(f).index(ln)
        d = np.diff(pk[:6]); sp = float(np.median(d[(d > 40) & (d < 120)]))
        y = pk[0] + k * sp
        c = Image.open(R / "data/scans" / SCAN[f]).convert("RGB").crop((int(0.05 * W), int(y - 1.0 * sp), int(0.97 * W), int(y + 1.0 * sp)))
        c = c.resize((1600, int(c.height * 1600 / c.width)))
        t = Image.new("RGB", (1600, c.height + 30), "white"); t.paste(c, (0, 30)); ImageDraw.Draw(t).text((6, 4), f"{f} line {ln}: {lab}", fill=(150, 0, 0), font=font)
        tiles.append(t)
    s = Image.new("RGB", (1600, sum(x.height for x in tiles)), "white"); yy = 0
    for x in tiles: s.paste(x, (0, yy)); yy += x.height
    s.save(out, quality=85)
