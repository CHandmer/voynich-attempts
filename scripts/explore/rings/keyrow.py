"""Decoder strip (Casey 2026-12-06): ring 3 copy 2 as 17 signs (positions 10-11, @169+v, are one sign), numbered 1-17. -> <W>/key17.png"""
import sys, json, numpy as np
from PIL import Image, ImageDraw, ImageFont
W = sys.argv[1]; F = ImageFont.load_default(size=22); FS = ImageFont.load_default(size=16)
im = Image.open(f"{W}/ring3.jpg"); n = im.width; rgb = np.concatenate([np.asarray(im), np.asarray(im)[:, :400]], 1)
c = json.load(open(f"{W}/ring3_cells.json"))["centres"][1]
c = c[:9] + [(c[9] + c[10]) / 2] + c[11:]                      # merge @169 + v into one sign
mids = [c[0] - 45] + [(c[k] + c[k + 1]) / 2 for k in range(16)] + [c[16] + 45]
mids[9], mids[10] = (c[8] + c[9] - 25) / 2 + 12, (c[9] + c[10] + 25) / 2 + 12   # widen the joined sign's cell a little
labs = ["o", "l", "d", "r", "v", "x", "k", "m", "f/p", "@169+v", "t", "r", "@170", "@171", "y", "c", "@172"]
cw, H = 100, 150; out = Image.new("RGB", (cw * 17 + 10, H + 90), "white"); d = ImageDraw.Draw(out)
for k in range(17):
    a, b = int(mids[k]), int(mids[k + 1]); cell = Image.fromarray(rgb[5:165, a:b].astype(np.uint8)); cell = cell.resize((int(cell.width * .9), int(cell.height * .9)))
    if cell.width > cw - 4: cell = cell.crop(((cell.width - cw + 4) // 2, 0, (cell.width - cw + 4) // 2 + cw - 4, cell.height))
    x = 5 + k * cw; d.text((x + cw // 2, 4), str(k + 1), fill=(150, 75, 20), font=F, anchor="mt")
    out.paste(cell, (x + (cw - cell.width) // 2, 34)); d.text((x + cw // 2, H + 40), labs[k], fill=(30, 30, 160), font=FS, anchor="mt")
    d.line([(x, 0), (x, H + 86)], fill=(225, 215, 200))
d.line([(5 + 17 * cw, 0), (5 + 17 * cw, H + 86)], fill=(225, 215, 200)); out.save(f"{W}/key17.png"); print(out.size)
