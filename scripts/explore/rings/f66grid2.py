import sys, json, numpy as np; S = sys.argv[1]
from PIL import Image, ImageDraw, ImageFont
F = ImageFont.load_default(size=18); FS = ImageFont.load_default(size=15)
im = Image.open("data/scans/118_66r.jpg").convert("RGB")
ov = json.load(open(f"{S}/f66_override.json")) if len(sys.argv) > 2 else {}
P = [(280,370),(285,430),(280,495),(295,550),(285,620),(290,675),(298,735),(305,780),(305,868),(310,912),(315,995),(295,1065),(300,1125),(295,1225),(310,1280),(300,1375),(310,1440),
     (310,1530),(320,1615),(320,1680),(315,1730),(340,1795),(350,1870),(345,1940),(350,2010),(345,2070),(345,2130),(350,2170),(355,2235),(350,2310),(350,2385),(355,2435),(350,2500),(345,2585)]
labs = "y o s sh y d o f @169 x air d sh y f f y o d s f c @172 x t o @195 l r t o x p d".split()
key = {"o":"1","l":"2","d":"3","r":"4/12","v":"5","x":"6","k":"7","m":"8","f":"9","p":"9","@169":"10","t":"11","@170":"13","@171":"14","y":"15","c":"16","@172":"17"}
cw, H, lh = 96, 120, 52
out = Image.new("RGB", (70 + cw * 17, 8 + (H + lh) * 2), "white"); d = ImageDraw.Draw(out)
for k in range(34):
    i, j = divmod(k, 17); y0 = 8 + i * (H + lh); x = 70 + j * cw
    X, Y = P[k]; c = im.crop((X - 55, Y - 45, X + 55, Y + 45)); c = c.resize((int(c.width * 0.8), int(c.height * 0.8)))
    out.paste(c, (x + (cw - c.width) // 2, y0 + (H - c.height) // 2))
    d.text((x + cw // 2, y0 + H + 4), labs[k], fill=(30, 30, 160), font=F, anchor="mt")
    d.text((x + cw // 2, y0 + H + 26), key.get(labs[k], "-"), fill=(150, 75, 20), font=FS, anchor="mt")
    d.text((x + 4, y0 + 2), str(k + 1), fill=(160, 160, 160), font=FS)
for i in range(2):
    d.text((8, 8 + i * (H + lh) + H // 2), ["1-17", "18-34"][i], fill=(0, 0, 0), font=F, anchor="lm")
    for j in range(18): d.line([(70 + j * cw, 8 + i * (H + lh)), (70 + j * cw, 8 + i * (H + lh) + H + lh - 4)], fill=(225, 215, 200))
out.save(f"{S}/f66r_grid.png"); print(out.size)
