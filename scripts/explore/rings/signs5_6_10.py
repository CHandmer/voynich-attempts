"""Signs 5, 6 and 10 (joined) from each of the 4 copies of f57v ring 3, enlarged 2x, for Casey's V/X comparison. -> site/data/numbers/signs_5_6_10.jpg"""
import json, numpy as np
from PIL import Image, ImageDraw, ImageFont
F = ImageFont.load_default(size=22)
im = Image.open("data/rings/ring3.jpg"); a = np.concatenate([np.asarray(im), np.asarray(im)[:, :400]], 1)
C = json.load(open("data/rings/ring3_cells.json"))["centres"]
cols = [("5", 4, 4, 50), ("6", 5, 5, 50), ("10 (joined)", 9, 10, 55)]
cw = [220, 220, 380]; out = Image.new("RGB", (60 + sum(cw), 40 + 4 * 300), "white"); d = ImageDraw.Draw(out)
x = 60
for (lab, i0, i1, pad), w in zip(cols, cw):
    d.text((x + w // 2, 8), lab, fill=(150, 75, 20), font=F, anchor="mt")
    for r in range(4):
        c = Image.fromarray(a[20:160, int(C[r][i0] - pad):int(C[r][i1] + pad)]); c = c.resize((c.width * 2, c.height * 2))
        if c.width > w - 10: c = c.crop(((c.width - w + 10) // 2, 0, (c.width - w + 10) // 2 + w - 10, c.height))
        out.paste(c, (x + (w - c.width) // 2, 40 + r * 300))
    x += w
for r in range(4): d.text((8, 40 + r * 300 + 140), f"#{r+1}", fill=(0, 0, 0), font=F)
out.save("site/data/numbers/signs_5_6_10.jpg", quality=90); print(out.size)
