"""DESCRIPTIVE (2026-12-14): image crops at the start of post-gap words, to look for a faint/erased q before post-gap o-words.
Uses own-OCR line boxes (site/data/boxes.json): for a ZL line with a drawing gap, the post-gap fragment is the box of that line
whose left edge is right of the first fragment. Output: contact sheets in the dir given as argv[1]."""
import sys, re, json, collections, pathlib, random
from PIL import Image, ImageDraw
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
R = HERE.parents[1]; OUT = pathlib.Path(sys.argv[1]); SCANS = {p.stem.split("_", 1)[1]: p for p in (R / "data/scans").glob("*.jpg")}
B = json.load(open(R / "site/data/boxes.json")); box = collections.defaultdict(list)
for k, v in B.items():
    for f, ln, x0, y0, x1, y1 in v: box[(f, ln)].append((x0, y0, x1, y1))
cases = collections.defaultdict(list)
for line in open(R / "data/raw/ZL3b-n.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"<(f\w+)\.(\d+),([@+*=&~]?)(\w)\w*>\s*(.*)", line)
    if not m or m.group(4) != "P" or "<->" not in m.group(5): continue
    segs = m.group(5).split("<->")
    if len(segs) != 2: continue
    w = re.split(r"[.,]", re.sub(r"<[^>]*>|[{}'!*%$\[\]]", "", segs[1]))[0]
    if not w: continue
    kind = "qo" if w.startswith("qo") else "o" if w.startswith("o") else "other"
    fr = sorted(box.get((m.group(1), m.group(2)), []))
    if fr: cases[kind].append((m.group(1), m.group(2), w, (min(b[0] for b in fr), min(b[1] for b in fr), max(b[2] for b in fr), max(b[3] for b in fr)), m.group(5)))
print({k: len(v) for k, v in cases.items()})
def sheet(items, name):
    tiles = []
    for f, ln, w, (x0, y0, x1, y1), txt in items:
        p = SCANS.get(f[1:])
        if not p: continue
        im = Image.open(p); c = im.crop((max(0, x0 - 60), y0 - 15, x1 + 60, y1 + 15)).convert("RGB"); c = c.resize((int(c.width * 0.9), int(c.height * 0.9)))
        t = Image.new("RGB", (c.width, c.height + 30), "white"); t.paste(c, (0, 30)); d = ImageDraw.Draw(t); d.text((5, 5), f"{f}.{ln}  post-gap word: {w}   ZL: " + re.sub(r"<(?!->)[^>]*>", "", txt)[:110], fill="black"); tiles.append(t)
    W = max(t.width for t in tiles); S = Image.new("RGB", (W, sum(t.height + 6 for t in tiles)), "white"); y = 0
    for t in tiles: S.paste(t, (0, y)); y += t.height + 6
    S.save(OUT / name); print(name, len(tiles))
rng = random.Random(0)
for kind in ("o",):
    it = rng.sample(cases[kind], min(12, len(cases[kind]))); [sheet(it[i:i + 3], f"{kind}_{i // 3}.png") for i in range(0, len(it), 3)]
