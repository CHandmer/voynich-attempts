"""Whole-ring strips for f57v: each unwrapped ring cut into rows (ring 3 cut at the start of each copy), stacked; -> <W>/rings_rows.jpg"""
import sys, numpy as np
from PIL import Image, ImageDraw, ImageFont
W = sys.argv[1]; F = ImageFont.load_default(size=26)
rings = [("Ring 4, outermost (ZL line f57v.2): words", "ring2.jpg", 4), ("Ring 3 (ZL line f57v.3): the 18-sign sequence, one copy per row", "ring3.jpg", [137, 1682, 3129, 4511, None]),
         ("Ring 2 (ZL line f57v.4): words", "ring4.jpg", 3), ("Ring 1, innermost (ZL line f57v.5): single signs, then words", "ring5.jpg", 3)]
blocks = []
for title, f, cut in rings:
    im = np.asarray(Image.open(f"{W}/{f}").convert("RGB")); n = im.shape[1]
    if isinstance(cut, int): xs = [round(i * n / cut) for i in range(cut + 1)]
    else: xs = cut[:-1] + [n + cut[0]]
    big = np.concatenate([im, im[:, :400]], 1)
    rows = [Image.fromarray(big[:, xs[i]:xs[i + 1]]) for i in range(len(xs) - 1)]
    wmax = max(r.width for r in rows); hdr = 56
    b = Image.new("RGB", (wmax, hdr + sum(r.height + 6 for r in rows)), "white"); d = ImageDraw.Draw(b); d.text((4, 12), title, fill=(0, 0, 0), font=F)
    y = hdr
    for r in rows: b.paste(r, (0, y)); y += r.height + 6
    blocks.append(b)
wmax = max(b.width for b in blocks); out = Image.new("RGB", (wmax, sum(b.height + 20 for b in blocks)), "white"); y = 0
for b in blocks: out.paste(b, (0, y)); y += b.height + 20
out.save(f"{W}/rings_rows.jpg", quality=88); print(out.size)
