"""Registered 2026-12-14 (NOTES): consecutive lines alternate their opening glyph. C1 ZL test split + permutation; C2 IT/GC; C3 own OCR."""
import sys, json, random, pathlib
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
UN = ("cth", "ckh", "cph", "cfh", "ch", "sh")
def on_eva(w):
    for u in UN:
        if w.startswith(u): return u
    return w[:1]
def stats(pages, lag):
    """pages: list of [(onset, para_first)]; -> n, same, expected (same-page chance over continuation lines)"""
    n = same = 0; exp = 0.0
    for L in pages:
        cont = [o for o, pf in L if not pf]; pc = Counter(cont); m = len(cont)
        if m <= lag + 1: continue
        for j in range(lag, len(L)):
            if any(L[k][1] for k in range(j - lag, j + 1)): continue
            a, b = L[j - lag][0], L[j][0]; n += 1; same += a == b; exp += (pc[a] - 1) / (m - 1)
    return n, same, exp
def ratio(pages, lag): n, s, e = stats(pages, lag); return dict(n=n, same=s / n if n else None, chance=e / n if n else None, ratio=s / e if e else None)
def perm_p(pages, B=2000, seed=0):
    r = random.Random(seed); obs = stats(pages, 1)[1]; le = 0
    for _ in range(B):
        sh = []
        for L in pages:
            idx = [j for j, (o, pf) in enumerate(L) if not pf]; ons = [L[j][0] for j in idx]; r.shuffle(ons); M = list(L)
            for j, o in zip(idx, ons): M[j] = (o, False)
            sh.append(M)
        le += stats(sh, 1)[1] <= obs
    return (le + 1) / (B + 1)
def ivtff(fname, onset, keep=None):
    pg = defaultdict(list)
    for l in G.parse(R / "data/raw" / fname):
        if not l.ltype.startswith("P") or not l.words: continue
        if keep and not keep(l.page): continue
        pg[l.page].append((onset(l.words[0]), bool(l.para_start)))
    return list(pg.values())
res = {}
split0 = json.load(open(R / "data/ocr/split/folio_split.json")); from vms.streams import _sp
test_pages = ivtff("ZL3b-n.txt", on_eva, keep=lambda p: _sp(p, split0) == "test")
res["C1_ZL_test"] = dict(lag1=ratio(test_pages, 1), lag2=ratio(test_pages, 2), lag3=ratio(test_pages, 3), pages=len(test_pages), perm_p_lag1=perm_p(test_pages))
c1 = res["C1_ZL_test"]; res["C1_pass"] = bool(c1["lag1"]["ratio"] <= 0.8 and c1["perm_p_lag1"] < 0.01 and c1["lag2"]["ratio"] >= 1.0); print("C1", json.dumps(c1), flush=True)
for name, f, o in (("IT2a", "IT2a-n.txt", on_eva), ("GC2a", "GC2a-n.txt", lambda w: w[:1])):
    pp = ivtff(f, o); res[f"C2_{name}"] = dict(lag1=ratio(pp, 1), lag2=ratio(pp, 2), para_marks=sum(pf for L in pp for _, pf in L))
res["C2_pass"] = all(res[f"C2_{k}"]["lag1"]["ratio"] <= 0.8 for k in ("IT2a", "GC2a"))
own = json.load(open(R / "data/ocr/own_transcription.json")); pp = []
for k, lines in sorted(own.items()):
    L = []
    for _, t in lines:
        ws = t.split()
        if not ws: continue
        o = on_eva(ws[0]); L.append((o, o in ("p", "f")))   # p/f-opening lines treated as paragraph-first (excluded from pairs)
    if L: pp.append(L)
res["C3_ownOCR"] = dict(lag1=ratio(pp, 1), lag2=ratio(pp, 2), images=len(pp)); res["C3_pass"] = bool(res["C3_ownOCR"]["lag1"]["ratio"] <= 0.8)
res["verdict"] = ("confirmed" + (", transcription-robust" if res["C2_pass"] and res["C3_pass"] else "")) if res["C1_pass"] else "not confirmed"
print(json.dumps({k: v for k, v in res.items()}, indent=0)); json.dump(res, open(R / "reports/line_onset_alt.json", "w"), indent=1)
