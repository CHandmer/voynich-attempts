"""Descriptive: distinct word counts, raw and under cumulative merges of plausible misreadings / scribal variants.
The merge list is ordered by how often the ZL transliterators themselves record the alternative ([a:b] readings), then by
graphical similarity. -> data/out_type_counts.json"""
import sys, json, pathlib, re
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from vms.ivtff import parse
L = list(parse(R / "data/raw/ZL3b-n.txt"))
def words(kind):
    out = []
    for l in L:
        if kind == "para" and not l.ltype.startswith("P"): continue
        out += [w for w in l.words if "?" not in w and "*" not in w and w]
    return out
STEPS = [("a = o (100+61 reader alternatives)", [("a", "o")]),
         ("r = s (76+42)", [("r", "s")]),
         ("y = o (25+25)", [("y", "o")]),
         ("sh = ch", [("sh", "ch")]),
         ("i-runs: iiin = iin = in, iir = ir", [("iii", "i"), ("ii", "i")]),
         ("e-runs: eee = ee = e", [("eee", "e"), ("ee", "e")]),
         ("gallows k = t, p = f", [("t", "k"), ("f", "p")]),
         ("bench gallows ckh = cth = cph = cfh", [("ckh", "ckh")])]   # already merged by k=t, p=f; kept for clarity
def apply(w, rules):
    for a, b in rules: w = w.replace(a, b)
    return w
res = {}
for kind in ("all", "para"):
    ws = words(kind); c = Counter(ws); rules = []; rows = [dict(step="raw (as transliterated)", types=len(c), tokens=len(ws), hapax=sum(v == 1 for v in c.values()))]
    for name, r in STEPS[:-1]:
        rules += r; m = Counter(apply(w, rules) for w in ws)
        rows.append(dict(step="+ " + name, types=len(m), tokens=len(ws), hapax=sum(v == 1 for v in m.values()), top=m.most_common(5)))
    # alternative: only sh=ch (Casey's example) on raw
    only = Counter(w.replace("sh", "ch") for w in ws)
    res[kind] = dict(rows=rows, sh_eq_ch_only=len(only), with_uncertain=len(Counter(w for l in L if (kind == "all" or l.ltype.startswith("P")) for w in l.words if w)))
    print(f"== {kind} text: {len(ws)} tokens (certain readings); {res[kind]['with_uncertain']} types if uncertain words are kept")
    for r in rows: print(f"   {r['step']:42s} types {r['types']:5d}  hapax {r['hapax']:5d} ({r['hapax']/r['types']:.0%})" + (f"  top: {' '.join(f'{a}:{b}' for a,b in r['top'][:4])}" if 'top' in r else ""))
    print(f"   sh = ch alone: {len(only)} types")
json.dump(res, open(R / "data/out_type_counts.json", "w"), indent=1)
