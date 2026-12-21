"""POST-HOC: does the slot x glyph x page-vocabulary description (v3, no explicit redup) reproduce the VMS
shuffle damage? Interpretation fixed before running: D_C(G7) near VMS 0.41 (and D_A near 0.24) -> the description
suffices for word-order information; well below -> real word-to-word dependency is missing from it.
-> data/out_g7_word_order.json"""
import sys, json, pathlib, random, math
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shootout as S, minimal_model_v3 as M3, word_order_test as W
alpha = json.load(open(R / "data/out_minimal_model_v3.json"))["alpha"]
shape = [(k, [len(l) for l in v]) for k, v in S.PAGES.items()]
g = M3.gen(shape, 0, alpha=alpha, redup=0.0)
corp = [(S.sp(k), g[k]) for k, _ in shape]
r = {"orig": [W.score(corp, s) for s in range(3)], "A": [W.score(W.shuffle(corp, "A", 100 + s), s) for s in range(3)],
     "C": [W.score(W.shuffle_slot(corp, 200 + s), s) for s in range(3)]}
o = np.array([x["tf_bits_per_word"] for x in r["orig"]])
for m in ("A", "C"):
    sh = np.array([x["tf_bits_per_word"] for x in r[m]]); r["D" + m] = float(sh.mean() - o.mean())
    r["sigma" + m] = float(math.sqrt(o.std(ddof=1) ** 2 + sh.std(ddof=1) ** 2))
json.dump(r, open(R / "data/out_g7_word_order.json", "w"), indent=1)
print(f"G7: orig {o.mean():.3f} bits/word  D_A {r['DA']:+.3f} ± {r['sigmaA']:.3f}  D_C {r['DC']:+.3f} ± {r['sigmaC']:.3f}   (VMS: D_A +0.238, D_C +0.406)")
