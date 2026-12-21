"""Line-level coherence: are words more similar to other words in the SAME line than to words in the NEXT line?
Measures over word pairs (len>=3): exact-equal rate, <=1-edit rate, shared 2-glyph prefix, shared 2-glyph suffix.
Ratio same-line / adjacent-line. Paragraph text only for VMS; prose/verse lines for languages."""
import sys, json, pathlib, itertools, random
import numpy as np
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
def stats(pairs):
    a = np.array([(x == y, Levenshtein.distance(x, y) <= 1, x[:2] == y[:2], x[-2:] == y[-2:]) for x, y in pairs], float)
    return a.mean(0)
def run(corpus):
    lines = [[w for w in l if len(w) >= 3] for _, ls in corpus for l in ls]
    same, adj = [], []
    for l, n in zip(lines, lines[1:]):
        if len(l) < 2 or not n: continue
        same += list(itertools.combinations(l, 2))
        adj += [(x, y) for x in l for y in n][:len(l) * (len(l) - 1) // 2 * 2]
    s, a = stats(same), stats(adj)
    return dict(same=s.tolist(), adj=a.tolist(), ratio=(s / np.maximum(a, 1e-9)).tolist(), n_same=len(same), n_adj=len(adj))
v = W.vms_lines(); N = W.total_chars(v)
C = {"VMS": v, "VMS Currier B": W.vms_lines("B"), "VMS Currier A": W.vms_lines("A"), "Latin": W.lang_lines(["pg23306.txt", "pliny_norm.txt"], N),
     "Italian": W.lang_lines(["pg1012.txt"], N), "Spanish": W.lang_lines(["pg2000.txt"], N), "German": W.lang_lines(["pg2229.txt"], N)}
res = {}
for k, c in C.items():
    r = run(c); res[k] = r
    print(f"{k:14s} same/adjacent ratios: exact {r['ratio'][0]:.2f}  <=1edit {r['ratio'][1]:.2f}  prefix2 {r['ratio'][2]:.2f}  suffix2 {r['ratio'][3]:.2f}   (same-line rates {', '.join(f'{x:.3f}' for x in r['same'])})")
json.dump(res, open(R / "data/out_line_coherence.json", "w"), indent=1)
