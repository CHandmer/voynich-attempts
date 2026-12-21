"""Pre-registered 2026-12-16 (NOTES): same-face vs cross-face similarity within a sheet."""
import re, sys, json, math, random, pathlib
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R)]
from vms.ivtff import parse
hdr = {}
for line in open(R / "data/raw/ZL3b-n.txt", encoding="latin-1"):
    m = re.match(r"<(f\w+)>\s+<!(.*)>", line)
    if m: hdr[m.group(1)] = dict(kv.split("=") for kv in m.group(2).replace("$", "").split() if "=" in kv)
zl = defaultdict(list)
for l in parse(R / "data/raw/ZL3b-n.txt"):
    if l.ltype.startswith("P"): zl[l.page] += [w for w in l.words if "?" not in w and "*" not in w]
own = {}
P = json.load(open(R / "site/data/pages.json")); O = json.load(open(R / "data/ocr/own_transcription.json"))
for p in P:
    if len(p.get("folios", [])) == 1 and f"{p['i']:03d}" in O: own[p["folios"][0]] = [w for _, t in O[f"{p['i']:03d}"] for w in t.split()]
leaf = lambda f: re.sub(r"[rv]\d*$", "", f)
sheets = defaultdict(list)
for f, d in hdr.items(): sheets[(d["Q"], d["B"])].append(f)
def units(words):
    rows = []
    for (q, b), fs in sheets.items():
        if any(not re.fullmatch(r"f\d+[rv]", f) for f in fs): continue
        lv = sorted({leaf(f) for f in fs}, key=lambda x: int(x[1:]))
        if len(lv) != 2: continue
        need = [lv[0] + "r", lv[0] + "v", lv[1] + "r", lv[1] + "v"]
        if not all(f in fs and len(words.get(f, [])) >= 40 for f in need): continue
        rows.append(((q, b), need))
    return rows
def hel(a, b):
    ks = set(a) | set(b); na, nb = sum(a.values()), sum(b.values())
    return sum(math.sqrt(a[k] / na * b[k] / nb) for k in ks)
def prof(words, kind):
    if kind == "word": return Counter(w for w in words if len(w) > 2)
    return Counter(bg for w in words for bg in zip("_" + w, w + "_"))
res = {}
for src, words in (("ZL", zl), ("ownOCR", own)):
    us = units(words); res[src] = dict(sheets=len(us), sheet_ids=[f"{q}{b}" for (q, b), _ in us])
    for kind in ("word", "bigram"):
        d = []
        for _, (ar, av, br, bv) in us:
            pr = {f: prof(words[f], kind) for f in (ar, av, br, bv)}
            same = (hel(pr[ar], pr[bv]) + hel(pr[av], pr[br])) / 2; cross = (hel(pr[ar], pr[br]) + hel(pr[av], pr[bv])) / 2
            d.append(same - cross)
        d = np.array(d); obs = float(d.mean()); rng = np.random.default_rng(0)
        null = (rng.choice([-1, 1], size=(20000, len(d))) * d).mean(1)
        p = float((np.abs(null) >= abs(obs)).mean()); res[src][kind] = dict(diff=obs, p_two=p, n_pos=int((d > 0).sum()), n=len(d), per_sheet=[round(float(x), 4) for x in d])
r = res["ZL"]["word"]; res["verdict"] = "written flat" if r["diff"] > 0 and r["p_two"] < 0.01 else "no face effect" if r["p_two"] >= 0.05 else "unclear"
print(json.dumps({k: (v if k == "verdict" else {kk: (vv if not isinstance(vv, dict) else {a: b for a, b in vv.items() if a != "per_sheet"}) for kk, vv in v.items()}) for k, v in res.items()}, indent=1))
json.dump(res, open(R / "reports/sheet_faces.json", "w"), indent=1)
