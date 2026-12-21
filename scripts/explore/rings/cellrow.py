import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd
F = ImageFont.load_default(size=18); FS = ImageFont.load_default(size=15)
def refine(rgb, rough, iters=20, band=(10, 170)):
    g = rgb.mean(2); bg = nd.median_filter(g, size=(1, 151)); ink = g < bg - 45; ink[:band[0]] = 0; ink[band[1]:] = 0
    lab, n = nd.label(ink); comps = []
    for k, sl in enumerate(nd.find_objects(lab)):
        a = (lab[sl] == k + 1).sum()
        if a >= 25: comps.append(((sl[1].start + sl[1].stop) / 2, a))
    c0 = np.array(rough, float); lo, hi = c0[0] - 40, c0[-1] + 40; cs = [c for c in comps if lo <= c[0] <= hi]
    for _ in range(iters):
        asg = [int(np.argmin(abs(c0 - c[0]))) for c in cs]; new = c0.copy()
        for k in range(len(c0)):
            m = [c for c, a in zip(cs, asg) if a == k]
            if m: new[k] = np.average([c[0] for c in m], weights=[c[1] for c in m])
        if np.allclose(new, c0): break
        c0 = new
    return list(c0)
def grid(rows, out, cw=96, H=150, scale=0.85, y0c=5, y1c=165):
    """rows: list of (rowlabel, rgb_array, centres, labels, numbers)"""
    ncol = max(len(r[2]) for r in rows); lh = 52
    im = Image.new("RGB", (70 + cw * ncol, 8 + (H + lh) * len(rows)), "white"); d = ImageDraw.Draw(im)
    for i, (rl, rgb, cen, labs, nums) in enumerate(rows):
        y0 = 8 + i * (H + lh); d.text((8, y0 + H // 2), rl, fill=(0, 0, 0), font=F, anchor="lm")
        mids = [cen[0] - 45] + [(cen[k] + cen[k + 1]) / 2 for k in range(len(cen) - 1)] + [cen[-1] + 45]
        for k in range(len(cen)):
            a, b = int(max(0, mids[k])), int(mids[k + 1]); c = Image.fromarray(rgb[y0c:y1c, a:b].astype(np.uint8))
            c = c.resize((max(1, int(c.width * scale)), int(c.height * scale)))
            if c.width > cw - 4: c = c.crop(((c.width - cw + 4) // 2, 0, (c.width - cw + 4) // 2 + cw - 4, c.height))
            im.paste(c, (70 + k * cw + (cw - c.width) // 2, y0 + (H - c.height) // 2))
            d.text((70 + k * cw + cw // 2, y0 + H + 4), labs[k], fill=(30, 30, 160), font=F, anchor="mt")
            d.text((70 + k * cw + cw // 2, y0 + H + 26), nums[k], fill=(150, 75, 20), font=FS, anchor="mt")
        for k in range(len(cen) + 1): d.line([(70 + k * cw, y0), (70 + k * cw, y0 + H + lh - 4)], fill=(225, 215, 200))
    im.save(out); return im.size
