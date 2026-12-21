"""POST HOC control (NOTES 2026-11-23) for line_initial H1: stratify by first glyph; does 'gX' at line start have X common in the interior while gX itself is rare there?
-> data/out_line_initial_strat.json"""
import sys, json, math, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini"]
from ivtff_parser import RAW_DIR, parse_ivtff
def run(folios):
    first, inter = [], []
    for f in folios:
        for l in f.loci:
            if l.locus_type == "P" and len(l.words) >= 3 and not l.is_para_start: first.append(l.words[0]); inter += l.words[1:-1]
    ic = collections.Counter(inter); voc = {w for w, c in ic.items() if c >= 5}; out = {}
    for g in "ydstpqo":
        F = [w for w in first if w[0] == g and len(w) > 1]; I = [w for w in inter if w[0] == g and len(w) > 1]
        lr = lambda ws: float(np.mean([math.log((ic[w[1:]] + 1) / (ic[w] + 1)) for w in ws]))   # log interior(X)/interior(gX)
        out[g] = dict(n_first=len(F), n_inter=len(I), strip_first=float(np.mean([w[1:] in voc for w in F])) if F else None,
                      strip_inter=float(np.mean([w[1:] in voc for w in I])) if I else None, logratio_first=lr(F) if F else None, logratio_inter=lr(I) if I else None)
    return out
ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
res = {k: run(v) for k, v in {"A": [f for f in ZL if f.language == "A"], "B": [f for f in ZL if f.language == "B"], "even": ZL[0::2], "odd": ZL[1::2]}.items()}
for k, r in res.items():
    print("==", k)
    for g, d in r.items():
        if d["n_first"] >= 20: print(f"  {g}: n first {d['n_first']:4d} inter {d['n_inter']:5d} | strip-in-vocab first {d['strip_first']:.2f} inter {d['strip_inter']:.2f} | log int(X)/int(gX) first {d['logratio_first']:+.2f} inter {d['logratio_inter']:+.2f}")
json.dump(res, open(R / "data/out_line_initial_strat.json", "w"), indent=1)
