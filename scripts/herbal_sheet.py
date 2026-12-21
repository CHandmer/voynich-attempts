"""Contact sheet of herbal page plant crops (text-masked union crops) by canvas id. Usage: herbal_sheet.py out.jpg id id ..."""
import sys, glob, pathlib, json
from PIL import Image, ImageDraw
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
P = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
ids = [int(x) for x in sys.argv[2:]]; TH = 360; im = Image.new("RGB", (len(ids) * (TH + 8), TH + 20), "white"); d = ImageDraw.Draw(im)
for k, i in enumerate(ids):
    f = glob.glob(str(D / f"img/drawings/{i:03d}_*_U.png")) or glob.glob(str(D / f"img/masked/{i:03d}_*.jpg"))
    t = Image.open(f[0]).convert("RGB"); t.thumbnail((TH, TH)); im.paste(t, (k * (TH + 8), 20)); d.text((k * (TH + 8) + 2, 2), P[i]["label"], fill=(0, 0, 180))
im.save(sys.argv[1], quality=88)
