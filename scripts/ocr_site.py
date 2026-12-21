"""Machine readings for the dashboard: whole aligned lines (data/ocr/lines) plus every segmented fragment
(data/ocr/frags) for folios without whole-line alignment. -> data/ocr/site_ocr.json {folio: [[loc, text, heldout]]}"""
import sys, json, pathlib, subprocess, tempfile, os, glob, zlib
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; model = sys.argv[1]
split0 = json.load(open(D / "ocr/split/folio_split.json"))
def held(f):
    if f in split0: return split0[f] == "test"
    return zlib.crc32(f.encode()) % 7 == 3
def run(paths):
    tmp = pathlib.Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR"))); args = []
    for p in paths: args += ["-i", p, str(tmp / (pathlib.Path(p).stem + ".txt"))]
    subprocess.run([str(R / ".venv/bin/kraken"), "-d", "cuda:0", *args, "ocr", "-s", "-m", model, "-B", "64"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {pathlib.Path(p).stem: ".".join(open(tmp / (pathlib.Path(p).stem + ".txt")).read().split()) for p in paths}
lines = sorted(glob.glob(str(D / "ocr/lines/*.png"))); frags = sorted(glob.glob(str(D / "ocr/frags/*.png")))
hl = run(lines); hf = run(frags)
out = {}
for st, t in hl.items():
    f, loc = st.split("_", 1); out.setdefault(f, []).append([loc, t, held(f)])
for v in out.values(): v.sort(key=lambda r: int(r[0]) if r[0].isdigit() else 0)
meta = json.load(open(D / "ocr/frags/_meta.json")); match = {m["frag"]: m for m in json.load(open(D / "ocr/frags_match.json"))}
pages = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
byc = {}
def reading_order(fr):
    """group fragments into rows by vertical centre (within half the median fragment height), then left to right"""
    fr = sorted(fr, key=lambda r: (r[0][1] + r[0][3]) / 2); hmed = sorted(b[3] - b[1] for b, _, _ in fr)[len(fr) // 2] if fr else 0; rows = []
    for r in fr:
        c = (r[0][1] + r[0][3]) / 2
        if rows and abs(c - rows[-1][0]) <= 0.5 * hmed: rows[-1][1].append(r); rows[-1][0] = sum((b[1] + b[3]) / 2 for b, _, _ in rows[-1][1]) / len(rows[-1][1])
        else: rows.append([c, [r]])
    return [(i, st, t) for i, (_, rr) in enumerate(rows) for _, st, t in sorted(rr, key=lambda r: r[0][0])]
for st, t in hf.items(): byc.setdefault(int(st[:3]), []).append((meta[st]["bbox"], st, t))
for ci, fr in byc.items():
    fols = pages[ci]["folios"]
    if all(f in out for f in fols): continue
    for y, st, t in reading_order(fr):
        if not t: continue
        m = match.get(st); f = m["folio"] if m else fols[0]
        if f in out and not out[f][0][0].startswith(("~", "≈")) and any(r[0].isdigit() for r in out[f]): continue
        loc = ("≈" + m["loc"]) if m else "~" + st[4:]
        out.setdefault(f, []).append([loc, t, held(f)])
json.dump(out, open(D / "ocr/site_ocr.json", "w"))
print(len(out), "folios with machine readings;", sum(map(len, out.values())), "rows")
