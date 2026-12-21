"""Pre-registered 2026-12-17 (NOTES): non-text features along hand 1's proposed sheet order (F1-F5, Holm), plus descriptive text features
and a contact sheet. -> reports/sheet_patterns.json, data/sheet_contact_h1.jpg"""
import re, json, pathlib, colorsys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.stats import spearmanr
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
rng = np.random.default_rng(20261217)
SH = json.load(open(R / "site/data/sheets.json"))["hands"]
PG = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
PL = json.load(open(R / "site/data/plants.json"))["canvases"]
scans = {r["i"]: r["file"] for r in json.load(open(D / "scans/index.json"))}
def paint(i):
    im = Image.open(D / "scans" / scans[i]).convert("RGB"); im = im.resize((im.size[0] // 8, im.size[1] // 8), Image.LANCZOS)
    a = np.asarray(im, float) / 255; br = a.mean(2)
    lab, n = ndimage.label(ndimage.binary_opening(br > 0.45, iterations=2))
    k = np.argmax(ndimage.sum(br > 0.45, lab, range(1, n + 1))) + 1; ys, xs = np.where(lab == k)
    y0, y1 = np.percentile(ys, [1, 99]).astype(int); x0, x1 = np.percentile(xs, [1, 99]).astype(int)
    c = a[y0:y1, x0:x1].reshape(-1, 3)
    mx, mn = c.max(1), c.min(1); v = mx; s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
    r, g, b = c.T; d = np.maximum(mx - mn, 1e-9)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60
    ok = (s > 0.25) & (v > 0.25)
    return dict(blue=float(np.mean(ok & (h >= 190) & (h <= 260))), red=float(np.mean(ok & ((h < 15) | (h > 340)))), green=float(np.mean(ok & (h >= 70) & (h <= 170))))
def words(p):
    n = 0; paras = 0
    for f, L in p.get("zl", {}).items():
        for loc, typ, t in L:
            if typ.startswith("P"): n += len([w for w in re.split(r"[.,]", re.sub(r"<[^>]*>|\{[^}]*\}|\[[^\]]*\]", "x", t)) if w])
            if typ == "P0" or typ.startswith("@P"): paras += 1
    return n, paras
h1 = SH[0]["sheets"]; QORD = "ABCDEFGHIJKLMNOPQRST"
rows = []
for s in h1:
    pis = [pg["i"] for pg in s["pages"]]
    pt = [paint(i) for i in pis]
    plants = [q for i in pis for q in PL.get(str(i), {}).get("plants", [])]
    wp = [words(PG[i]) for i in pis]
    rows.append(dict(id=s["id"], pos=s["pos"], F1=QORD.index(s["quire"]) * 10 + int(s["bif"]),
                     F2=(np.mean([q.get("style") == "stylised" for q in plants]) if plants else None), n_plants=len(plants),
                     F3=np.mean([x["blue"] for x in pt]), F4=np.mean([x["red"] for x in pt]), F5=np.mean([x["green"] for x in pt]),
                     words_pp=np.mean([w[0] for w in wp]), paras_pp=np.mean([w[1] for w in wp]),
                     roots=[q.get("root") for q in plants], leaves=[q.get("leaf_shape") for q in plants], styles=[q.get("style") for q in plants],
                     folios=[pg["f"] for pg in s["pages"]]))
def test(key):
    xs = [(r["pos"], r[key]) for r in rows if r[key] is not None]; pos = np.array([a for a, _ in xs]); v = np.array([b for _, b in xs], float)
    rho = spearmanr(pos, v)[0]; null = np.array([spearmanr(rng.permutation(pos), v)[0] for _ in range(10000)])
    return dict(rho=float(rho), p=float((np.sum(np.abs(null) >= abs(rho) - 1e-12) + 1) / 10001), n=len(xs))
T = {k: test(k) for k in ["F1", "F2", "F3", "F4", "F5"]}
order = sorted(T, key=lambda k: T[k]["p"]); m = len(order); run = 0
for j, k in enumerate(order): run = max(run, min(1, (m - j) * T[k]["p"])); T[k]["holm"] = run; T[k]["tracks"] = run < 0.05
desc = {k: dict(rho=float(spearmanr([r["pos"] for r in rows], [r[k] for r in rows])[0])) for k in ["words_pp", "paras_pp"]}
out = dict(tests=T, descriptive=desc, sheets=[{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in r.items()} for r in rows])
json.dump(out, open(R / "reports/sheet_patterns.json", "w"), indent=1, default=float)
for k, v in T.items(): print(k, {a: round(b, 3) if isinstance(b, float) else b for a, b in v.items()})
print(desc)
for r in rows: print(r["pos"], r["id"], r["F1"], None if r["F2"] is None else round(r["F2"], 2), round(r["F3"], 4), round(r["F4"], 4), round(r["F5"], 3), round(r["words_pp"]), r["styles"], r["roots"])
# contact sheet: one row per sheet, 4 pages
TH = 150; W = 4 * 110 + 120
cs = Image.new("RGB", (W, TH * len(h1)), "white"); dr = ImageDraw.Draw(cs)
for k, s in enumerate(h1):
    dr.text((4, k * TH + 60), f"{s['pos']:>2} {s['id']}", fill="black")
    for j, pg in enumerate(sorted(s["pages"], key=lambda q: q["i"])):
        t = Image.open(R / f"data/web/thumbs/{pg['i']:03d}.jpg").convert("RGB"); t.thumbnail((108, TH - 4)); cs.paste(t, (120 + j * 110, k * TH + 2))
cs.save(D / "sheet_contact_h1.jpg", quality=85); print("contact sheet", cs.size)
