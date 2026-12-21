import sys, json, numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
S = sys.argv[1]
im = Image.open(f"{S}/ring3.jpg"); W = im.width
rgb = np.concatenate([np.asarray(im), np.asarray(im)[:, :400]], 1); g = rgb.mean(2)
bg = nd.median_filter(g, size=(1, 151))[:, :]
ink = (g < bg - 45); ink[:, :] &= True
lab, n = nd.label(ink); objs = nd.find_objects(lab)
comps = []
for k, sl in enumerate(objs):
    area = (lab[sl] == k + 1).sum()
    if area < 25: continue
    ys, xs = sl; comps.append(((xs.start + xs.stop) / 2, xs.start, xs.stop, ys.start, ys.stop, area))
cuts = [137, 1682, 3129, 4511, W + 137]
rough = [[35,90,150,210,268,335,405,455,520,580,618,680,760,820,905,990,1050,1135],
         [40,92,152,205,245,320,380,430,490,545,580,630,680,740,830,920,965,1035],
         [35,92,150,205,265,325,395,445,515,565,600,650,710,765,830,905,960,1025],
         [40,68,105,158,235,265,315,365,450,515,540,600,660,715,800,870,915,965]]
cells = []; cen = []
for i in range(4):
    c0 = np.array([x * 4 / 3 + cuts[i] - 20 for x in rough[i]], float)
    cs = [c for c in comps if cuts[i] - 10 <= c[0] < cuts[i + 1] - 10]
    for _ in range(20):
        asg = [int(np.argmin(abs(c0 - c[0]))) for c in cs]
        new = c0.copy()
        for k in range(18):
            m = [c for c, a in zip(cs, asg) if a == k]
            if m: new[k] = np.average([c[0] for c in m], weights=[c[5] for c in m])
        if np.allclose(new, c0): break
        c0 = new
    if i == 3: c0[15], c0[16], c0[17] = 5685, 5722, 5800   # manual fix (checked visually)
    cen.append([float(x) for x in c0])
    mids = [int(c0[0] - 45)] + [int((c0[k] + c0[k + 1]) / 2) for k in range(17)] + [int(c0[17] + 45)]
    cells.append([[mids[k], mids[k + 1]] for k in range(18)])
json.dump(dict(cells=cells, centres=cen), open(f"{S}/ring3_cells.json", "w"))
ZL = [["o","l","d","r","v","x","k","m","f","@169","v","t","r","@170","@171","y","I","@172"],
      ["o","l","d","r","v","x","k","m","f","@169","v","t","r","@170","@171","y","c","@172"],
      ["o","l","d","r","v","x","k","m","p","@169","v","t","r","@170","@171","y","c","@172"],
      ["o","l","d","r","v","x","k","m","p","@169","v","t","r","@170","@171","y","c","@172"]]
cw, H, lh = 96, 150, 40
font = ImageFont.load_default(size=18)
out = Image.new("RGB", (60 + cw * 18, 34 + (H + lh) * 4), "white"); d = ImageDraw.Draw(out)
for k in range(18): d.text((60 + k * cw + cw // 2, 8), str(k + 1), fill=(120, 60, 20), font=font, anchor="mt")
for i, row in enumerate(cells):
    y0 = 34 + i * (H + lh); d.text((4, y0 + H // 2), f"#{i+1}", fill=(0, 0, 0), font=font, anchor="lm")
    for k, (a, b) in enumerate(row):
        c = Image.fromarray(rgb[5:165, max(0, a):b].astype(np.uint8)); c = c.resize((max(1, int(c.width * 0.85)), int(c.height * 0.85)))
        if c.width > cw - 4: c = c.crop(((c.width - cw + 4) // 2, 0, (c.width - cw + 4) // 2 + cw - 4, c.height))
        out.paste(c, (60 + k * cw + (cw - c.width) // 2, y0 + (H - c.height) // 2))
        d.text((60 + k * cw + cw // 2, y0 + H + 6), ZL[i][k], fill=(30, 30, 160), font=font, anchor="mt")
    for k in range(19): d.line([(60 + k * cw, y0), (60 + k * cw, y0 + H + lh - 4)], fill=(225, 215, 200))
out.save(f"{S}/ring3_grid.png"); print(out.size, [len(r) for r in cells])
