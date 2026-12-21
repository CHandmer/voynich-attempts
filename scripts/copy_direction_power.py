"""POST-HOC power control for copy_direction.py (after its result): the shootout's G2 self-citation generator (copies-and-mutates words from the
previous 3 rows or earlier on the page; held-out page/line shapes) must show D1 > 0; G0 (independent words) must not. -> data/out_copy_direction_power.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import shootout as SH, copy_direction as CD
out = {}
for name, g in (("G2 self-citation", SH.G2), ("G0 independent words", SH.G0)):
    for seed in (0, 1):
        pages = g(seed); P = {k: dict(rows=[[(w, i >= len(l) / 2) for i, w in enumerate(l)] for l in v if len(l) >= 3], pstart=[False] * 999) for k, v in pages.items()}
        for k in P: P[k]["pstart"] = [False] * len(P[k]["rows"])
        r = CD.analyse(P); out[f"{name} seed {seed}"] = r
        print(f"{name:22s} seed {seed} pages {r['pages']} D1 {r['D'][0]:+.3f} ± {r['D_se'][0]:.3f}  D2 {r['D'][1]:+.3f}  D3 {r['D'][2]:+.3f}  A1 {r['A'][0]:.4f} B1 {r['B'][0]:.4f}  exact D1 {r['Dexact'][0]:+.3f}", flush=True)
json.dump(out, open(R / "data/out_copy_direction_power.json", "w"), indent=1)
