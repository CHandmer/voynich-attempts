"""v1 training data: every kraken fragment on every text page, read by a recognition model, matched to the best
word-aligned span of a ZL line on the same canvas. Accept if normalized edit distance <= MAXD (exact match for very
short labels). Labels are ZL text (never the model's reading); the model only decides WHICH ZL span goes with an image.
Usage: build_fragments.py MODEL [MAXD=0.35]
Outputs data/ocr/frags/<canvas>_<k>.png/.gt.txt, data/ocr/frags_match.json, data/ocr/split_v1/*.txt"""
import sys, json, pathlib, re, zlib, subprocess, tempfile, os
import numpy as np
from lxml import etree
from PIL import Image, ImageDraw
from rapidfuzz.distance import Levenshtein
from rapidfuzz import fuzz
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
from build_lines import label
MODEL = sys.argv[1]; MAXD = float(sys.argv[2]) if len(sys.argv) > 2 else 0.35
FR = D / "ocr/frags"; FR.mkdir(parents=True, exist_ok=True)
pages = [p for p in json.load(open(R / "site/data/pages.json")) if p["folios"]]
raw = {}
for line in open(D / "raw/ZL3b-n.txt", encoding="latin-1"):
    m = re.match(r"^<(f\w+)\.(\w+),.(\w+)>\s*(.*)$", line.rstrip("\n"))
    if m: raw.setdefault(m.group(1), []).append((m.group(2), m.group(3), label(m.group(4))))
scans = {r["i"]: r["file"] for r in json.load(open(D / "scans/index.json"))}

# 1. crop fragments
frag_meta = {}
if not (FR / "_cropped.ok").exists():
    for p in pages:
        xml = D / f"ocr/seg_all/{p['i']:03d}.xml"
        if not xml.exists(): continue
        t = etree.parse(str(xml)); ns = {"a": t.getroot().nsmap[None]}
        im = Image.open(D / "scans" / scans[p["i"]]).convert("L"); bg = int(np.median(np.asarray(im.resize((200, 200)))))
        for k, l in enumerate(t.findall(".//a:TextLine", ns)):
            pe = l.find(".//a:Polygon", ns)
            if pe is None: continue
            poly = np.array([float(v) for v in pe.get("POINTS").replace(",", " ").split()]).reshape(-1, 2)
            x0, y0 = poly.min(0).astype(int); x1, y1 = poly.max(0).astype(int) + 1
            w, h = x1 - x0, y1 - y0
            if w < 1.2 * h or h < 20: continue
            crop = im.crop((x0, y0, x1, y1)); mask = Image.new("L", crop.size, 0)
            ImageDraw.Draw(mask).polygon([(float(a - x0), float(b - y0)) for a, b in poly], fill=255)
            Image.composite(crop, Image.new("L", crop.size, bg), mask).save(FR / f"{p['i']:03d}_{k:03d}.png")
            frag_meta[f"{p['i']:03d}_{k:03d}"] = dict(bbox=[int(x0), int(y0), int(x1), int(y1)])
    json.dump(frag_meta, open(FR / "_meta.json", "w")); (FR / "_cropped.ok").touch()
frag_meta = json.load(open(FR / "_meta.json"))
print(len(frag_meta), "fragments")

# 2. read them with the model
tmp = pathlib.Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
names = sorted(frag_meta); args = []
for n in names: args += ["-i", str(FR / f"{n}.png"), str(tmp / f"{n}.txt")]
subprocess.run([str(R / ".venv/bin/kraken"), "-d", "cuda:0", *args, "ocr", "-s", "-m", MODEL, "-B", "64"], check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
hyp = {n: " ".join(open(tmp / f"{n}.txt").read().split()) for n in names}

# 3. match each fragment to a word-aligned ZL span on its canvas
def best_span(h, t):
    if not t: return None
    al = fuzz.partial_ratio_alignment(h, t)
    if al is None: return None
    starts = [0] + [m.end() for m in re.finditer(" ", t)]; ends = [m.start() for m in re.finditer(" ", t)] + [len(t)]
    s0, e0 = al.dest_start, al.dest_end
    cs = sorted(starts, key=lambda s: abs(s - s0))[:3]; ce = sorted(ends, key=lambda e: abs(e - e0))[:3]
    best = None
    for s in cs:
        for e in ce:
            if e <= s: continue
            d = Levenshtein.distance(h, t[s:e])
            if best is None or d < best[0]: best = (d, s, e)
    return best
canvas_of = {}
for n in names: canvas_of.setdefault(int(n[:3]), []).append(n)
pmap = {p["i"]: p for p in pages}
split0 = json.load(open(D / "ocr/split/folio_split.json"))
def split_of(f):
    if f in split0: return split0[f]
    r = zlib.crc32(f.encode()) % 7
    return "test" if r == 3 else "val" if r == 6 else "train"
matches = []
for ci, ns_ in canvas_of.items():
    cand = [(f, loc, typ, t) for f in pmap[ci]["folios"] for (loc, typ, t) in raw.get(f, [])]
    taken = {}
    for n in ns_:
        h = hyp[n]
        if len(h.replace(" ", "")) < 2: continue
        best = None
        for (f, loc, typ, t) in cand:
            b = best_span(h, t)
            if b is None: continue
            nd = b[0] / max(len(t[b[1]:b[2]]), 1)
            if best is None or nd < best[0]: best = (nd, f, loc, typ, b[1], b[2], t[b[1]:b[2]])
        if best is None: continue
        nd, f, loc, typ, s, e, lab = best
        n_ok = len(lab.replace(" ", ""))
        if "?" in lab or n_ok < 2: continue
        if not (nd <= MAXD and n_ok >= 4 or nd == 0): continue
        key = (f, loc)
        clash = [m for m in taken.get(key, []) if not (e <= m["s"] or s >= m["e"])]
        if clash and all(c["nd"] <= nd for c in clash): continue
        for c in clash: c["drop"] = True
        m = dict(frag=n, folio=f, loc=loc, ltype=typ, s=s, e=e, label=lab, hyp=h, nd=nd, split=split_of(f))
        taken.setdefault(key, []).append(m); matches.append(m)
matches = [m for m in matches if not m.get("drop")]
SP = D / "ocr/split_v1"; SP.mkdir(exist_ok=True)
lists = {"train": [], "val": [], "test": []}
for m in matches:
    open(FR / f"{m['frag']}.gt.txt", "w").write(m["label"])
    lists[m["split"]].append(str(FR / f"{m['frag']}.png"))
for k, v in lists.items(): open(SP / f"{k}.txt", "w").write("\n".join(v) + "\n")
json.dump(matches, open(D / "ocr/frags_match.json", "w"))
from collections import Counter
print("matched", len(matches), "of", len(names), {k: len(v) for k, v in lists.items()},
      "chars", sum(len(m["label"]) for m in matches), "ltypes", Counter(m["ltype"][0] for m in matches).most_common(6),
      "folios", len(set(m["folio"] for m in matches)))
