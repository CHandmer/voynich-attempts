"""Pre-registered (NOTES 2026-11-23): y/d+ch/sh share among first words of labels and circular/radial loci. -> data/out_unit_start.json"""
import sys, json, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts")]
from ivtff_parser import RAW_DIR, parse_ivtff
from line_start_checks import CLS
ZL = parse_ivtff(RAW_DIR / "ZL3b-n.txt"); pre = CLS["y/d+ch/sh"]; ch = CLS["ch/sh"]; out = {}
for name, types in (("labels", "L"), ("circular+radial", "CR"), ("circular", "C"), ("radial", "R")):
    U = [l.words for f in ZL for l in f.loci if l.locus_type in types and l.words]
    first = [u[0] for u in U]; rest = [w for u in U if len(u) >= 3 for w in u[1:]]; f3 = [u[0] for u in U if len(u) >= 3]
    out[name] = dict(units=len(U), share_prefix_first=float(np.mean([pre(w) for w in first])), n_prefix_first=int(sum(map(pre, first))),
                     share_prefix_rest=float(np.mean([pre(w) for w in rest])) if rest else None,
                     ch_first_3plus=float(np.mean([ch(w) for w in f3])) if f3 else None, ch_rest=float(np.mean([ch(w) for w in rest])) if rest else None)
    print(name, out[name])
L, CR = out["labels"]["share_prefix_first"], out["circular+radial"]["share_prefix_first"]
out["verdict"] = "first word of any unit" if L >= 0.05 and CR >= 0.05 else ("convention of running/wrapped lines" if L <= 0.02 and CR <= 0.02 else f"mixed (labels {L:.3f}, C+R {CR:.3f})")
print("VERDICT:", out["verdict"]); json.dump(out, open(R / "data/out_unit_start.json", "w"), indent=1)
