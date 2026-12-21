"""Positional gradient along the line: does word form change with relative position in the line (excluding the first
and last word)? Mean word length and glyph-class frequencies by relative-position quintile; Jensen-Shannon divergence
of first-glyph distribution between quintile 1 and 5 (interior words only), vs shuffled-within-line null."""
import sys, json, pathlib, random, math
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import word_order_test as W
from line_position import jsd
def grad(lines):
    q = [Counter() for _ in range(5)]; ql = [[] for _ in range(5)]
    for l in lines:
        mid = l[1:-1]
        if len(mid) < 5: continue
        for i, w in enumerate(mid):
            k = min(4, int(5 * i / len(mid))); q[k][w[0]] += 1; ql[k].append(len(w))
    return jsd(q[0], q[4]), [float(np.mean(x)) for x in ql]
v = W.vms_lines(); N = W.total_chars(v)
C = {"VMS": v, "VMS Currier B": W.vms_lines("B"), "Latin": W.lang_lines(["pg23306.txt", "pliny_norm.txt"], N), "Italian": W.lang_lines(["pg1012.txt"], N), "Spanish": W.lang_lines(["pg2000.txt"], N)}
res = {}
for k, c in C.items():
    lines = [l for _, ls in c for l in ls]
    j, lens = grad(lines); rng = random.Random(0); nulls = []
    for _ in range(10):
        sl = []
        for l in lines:
            m = l[1:-1]; m = m[:]; rng.shuffle(m); sl.append([l[0]] + m + [l[-1]] if len(l) > 1 else l)
        nulls.append(grad(sl)[0])
    res[k] = dict(jsd_q1_q5=j, null=float(np.mean(nulls)), null_sd=float(np.std(nulls)), mean_len_by_quintile=lens)
    print(f"{k:14s} first-glyph JSD q1 vs q5 (interior words) {j:.4f}  null {np.mean(nulls):.4f}±{np.std(nulls):.4f}   mean len by quintile {' '.join(f'{x:.2f}' for x in lens)}")
json.dump(res, open(R / "data/out_line_gradient.json", "w"), indent=1)
