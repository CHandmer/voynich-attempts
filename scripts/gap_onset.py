"""Pre-registered 2026-12-16 (NOTES): line-onset avoidance at <-> drawing gaps. Train pages; ZL external, IT2a cross-check. -> reports/gap_onset.json"""
import sys, re, json, random, pathlib
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
from vms.ivtff import clean
from vms.streams import _sp
UN = ("cth", "ckh", "cph", "cfh", "ch", "sh")
def on(w):
    for u in UN:
        if w.startswith(u): return u
    return w[:1]
split0 = json.load(open(R / "data/ocr/split/folio_split.json"))
LOC = re.compile(r"<(f\w+)\.(\w+),(.)(\w+)>\s*(.*)")
def pages(fname):
    pg = defaultdict(list)
    for raw in open(R / "data/raw" / fname, encoding="latin-1"):
        m = LOC.match(raw.rstrip("\n"))
        if not m: continue
        f, loc, mark, lt, txt = m.groups()
        if not lt.startswith("P") or _sp(f, split0) != "train": continue
        segs = [[w for w in re.split(r"[.,]+", clean(sg)) if w] for sg in txt.split("<->")]
        if not segs or not segs[0] and len(segs) == 1: continue
        first = next((sg[0] for sg in segs if sg), None)
        if first is None: continue
        gaps = [on(sg[0]) for sg in segs[1:] if sg] if segs[0] else [on(sg[0]) for sg in segs[1:] if sg][1:]
        pg[f].append(dict(first=on(first), gaps=gaps, pf="<%>" in txt))
    return pg
def pairs(pg, q):
    """-> {page: [(a, b)]} of compared onsets"""
    out = defaultdict(list)
    for f, L in pg.items():
        for j, l in enumerate(L):
            up = L[j - 1] if j else None
            if q == "C0":
                if up and not l["pf"] and not up["pf"]: out[f].append((up["first"], l["first"]))
            elif q == "Q1":
                if not l["pf"]: out[f] += [(l["first"], g) for g in l["gaps"]]
            elif q == "Q2":
                if up and not l["pf"] and not up["pf"]: out[f] += [(up["first"], g) for g in l["gaps"]]
            elif q == "Q3":
                if up and not l["pf"] and not up["pf"] and up["gaps"]:
                    out[f] += [(up["gaps"][min(k, len(up["gaps"]) - 1)], g) for k, g in enumerate(l["gaps"])]
    return out
def test(pp, B=2000, seed=0):
    r = random.Random(seed); obs = sum(a == b for v in pp.values() for a, b in v); n = sum(len(v) for v in pp.values())
    null = []
    for _ in range(B):
        m = 0
        for v in pp.values():
            bs = [b for _, b in v]; r.shuffle(bs); m += sum(a == b for (a, _), b in zip(v, bs))
        null.append(m)
    mu = sum(null) / B
    return dict(n=n, matches=obs, null_mean=round(mu, 2), ratio=round(obs / mu, 3) if mu else None, p_low=(sum(x <= obs for x in null) + 1) / (B + 1),
                avoid=bool(mu and obs / mu <= 0.8 and (sum(x <= obs for x in null) + 1) / (B + 1) < 0.05))
res = {}
for name, f in (("ZL", "ZL3b-n.txt"), ("IT2a", "IT2a-n.txt")):
    pg = pages(f); res[name] = {q: test(pairs(pg, q)) for q in ("C0", "Q1", "Q2", "Q3")}
    res[name]["gap_lines"] = sum(1 for L in pg.values() for l in L if l["gaps"]); res[name]["pages"] = len(pg)
    print(name, json.dumps(res[name]), flush=True)
z = res["ZL"]; res["void"] = not z["C0"]["avoid"]
res["reading"] = "void (control failed)" if res["void"] else ("column (Q3)" if z["Q3"]["avoid"] else "") + (" row (Q1/Q2)" if z["Q1"]["avoid"] or z["Q2"]["avoid"] else "") or "gap starts not under the rule"
print(res["reading"]); json.dump(res, open(R / "reports/gap_onset.json", "w"), indent=1)
