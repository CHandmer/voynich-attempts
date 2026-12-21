"""Descriptive (Casey 2026-11-19: "Is there strong evidence the text was written left-right, top to bottom?"). From our own segmentation:
(1) margin alignment: per text block, spread of row left edges vs right edges (a left-to-right writer aligns the left edge, right edge ragged);
(2) right-margin cramming: glyph pitch (ALTO CTC positions) in the last vs first fifth of full-width fragment rows, compared with short rows;
(3) top-to-bottom (ZL, external): where the short line of a paragraph sits (last vs first) and where the gallows-initial line sits.
-> data/out_writing_direction.json"""
import json, re, glob, pathlib, numpy as np, sys
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R))
meta = json.load(open(D / "ocr/frags/_meta.json")); own = json.load(open(D / "ocr/own_transcription.json")); out = {}
pages = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
# (1) margins on text-dominated pages: rows = fragments grouped by vertical centre; edges relative to the page's text block
L, Rr, W = [], [], []
for s, rows in own.items():
    if pages.get(int(s), {}).get("section") not in ("text only", "stars/recipes", "biological"): continue
    fr = sorted([meta[f"{s}_{fid}"]["bbox"] for fid, t in rows if f"{s}_{fid}" in meta and len(t.split()) >= 3], key=lambda b: (b[1] + b[3]) / 2)
    if len(fr) < 8: continue
    hmed = np.median([b[3] - b[1] for b in fr]); rr = []
    for b in fr:
        c = (b[1] + b[3]) / 2
        if rr and abs(c - rr[-1][0]) <= 0.5 * hmed: rr[-1][1].append(b)
        else: rr.append([c, [b]])
    l = np.array([min(b[0] for b in g) for _, g in rr]); r = np.array([max(b[2] for b in g) for _, g in rr]); w = np.median(r - l)
    L.append(np.median(np.abs(l - np.median(l))) / w); Rr.append(np.median(np.abs(r - np.median(r))) / w)
out["margins"] = dict(pages=len(L), left_mad_over_width=float(np.median(L)), right_mad_over_width=float(np.median(Rr)), frac_pages_left_tighter=float(np.mean(np.array(L) < np.array(Rr))))
print("margins:", out["margins"])
# (2) cramming: glyph pitch from ALTO CTC positions, last fifth vs first fifth of the fragment
full, short = [], []
for x in glob.glob(str(D / "glyphs/alto/*.xml")):
    st = pathlib.Path(x).stem; s = st[:3]
    if pages.get(int(s), {}).get("section") not in ("text only", "stars/recipes", "biological") or st not in meta: continue
    hp = [int(h) for h in re.findall(r'<Glyph [^>]*HPOS="(\d+)"', open(x).read())]
    if len(hp) < 25: continue
    d = np.diff(hp); n = len(d); a, b = np.median(d[: n // 5]), np.median(d[-n // 5:])
    if a <= 0: continue
    (full if len(hp) >= 40 else short).append(b / a)
out["cramming"] = dict(n_long=len(full), long_end_over_start=float(np.median(full)), n_short=len(short), short_end_over_start=float(np.median(short)))
print("cramming (glyph pitch, last fifth / first fifth):", out["cramming"])
# (3) top-to-bottom: paragraph line lengths by position (ZL; external check)
from vms.ivtff import parse
paras, cur = [], []
for l in parse(D / "raw/ZL3b-n.txt"):
    if not l.ltype.startswith("P"): continue
    if l.para_start and cur: paras.append(cur); cur = []
    cur.append(l)
paras.append(cur); paras = [p for p in paras if len(p) >= 3]
first = np.mean([len(p[0].words) for p in paras]); mid = np.mean([len(x.words) for p in paras for x in p[1:-1]]); last = np.mean([len(p[-1].words) for p in paras])
gal = lambda l: bool(l.words) and l.words[0][:1] in "ptkf" or (len(l.words[0]) > 1 and l.words[0][1:2] in "ptkf" if l.words else False)
out["paragraphs"] = dict(n=len(paras), words_first=float(first), words_mid=float(mid), words_last=float(last),
                         gallows_initial_first=float(np.mean([gal(p[0]) for p in paras])), gallows_initial_last=float(np.mean([gal(p[-1]) for p in paras])))
print("paragraphs:", out["paragraphs"]); json.dump(out, open(D / "out_writing_direction.json", "w"), indent=1)
