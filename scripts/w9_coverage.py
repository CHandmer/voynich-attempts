"""Free check (advisor 2026-12-03): per text, W9 E beside bucket coverage = share of adjacent within-line pairs whose previous word is in
the text's top-30 types AND whose rest-of-word is in its top-60 rests (the only informative cells). -> data/out_w9_coverage.json"""
import sys, json, pickle, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C
T = pickle.load(open(C.CACHE, "rb")); res = json.load(open(C.OUT)); out = {}
for name, P in T.items():
    if C.cls(name) not in ("VMS", "Bible", "Verse", "Timm"): continue
    C.set_text_class(name)
    W = collections.Counter(w for p in P for l in p["lines"] for w in l); topw = {w for w, _ in W.most_common(30)}
    RR = collections.Counter("".join(C.glyphs(w)[1:]) for p in P for l in p["lines"] for w in l); topr = {r for r, _ in RR.most_common(60)}
    pr = [(a, b) for p in P for l in p["lines"] for a, b in zip(l, l[1:])]
    cov = np.mean([a in topw and "".join(C.glyphs(b)[1:]) in topr for a, b in pr]); tw = np.mean([a in topw for a, b in pr])
    e = res["cells"].get(name, {}).get("W9", {}); out[name] = dict(E=e.get("E"), z=e.get("z"), coverage=float(cov), prev_top30=float(tw))
for k, v in sorted(out.items(), key=lambda x: x[1]["coverage"]): print(f"{k:28s} E {v['E']:+.4f} z {v['z']:+6.1f}  cov {v['coverage']:.3f}  prev_top30 {v['prev_top30']:.3f}")
json.dump(out, open(R / "data/out_w9_coverage.json", "w"), indent=1)
