import sys, re
from lxml import etree
from PIL import Image, ImageDraw
xml, img, out = sys.argv[1:4]
t = etree.parse(xml); ns = {"a": t.getroot().nsmap[None]}
im = Image.open(img).convert("RGB"); d = ImageDraw.Draw(im)
lines = t.findall(".//a:TextLine", ns)
for k, l in enumerate(lines):
    bl = [int(float(v)) for v in l.get("BASELINE").replace(",", " ").split()]
    pts = list(zip(bl[::2], bl[1::2])); d.line(pts, fill=(255, 0, 0), width=6)
    poly = l.find(".//a:Polygon", ns)
    if poly is not None:
        p = [int(float(v)) for v in poly.get("POINTS").replace(",", " ").split()]
        d.polygon(list(zip(p[::2], p[1::2])), outline=(0, 0, 255), width=3)
    d.text((pts[0][0] - 60, pts[0][1] - 30), str(k), fill=(0, 128, 0), font_size=40)
im.thumbnail((1100, 1100)); im.save(out)
print(len(lines), "lines")
