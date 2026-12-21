"""Exploratory (post-hoc to parts_inventory): for VMS 2-morph words A+B where A and B are both common whole words, how often is 'A B' written
as two adjacent words, against the rate expected from word frequencies? Comparison: Latin with the same procedure."""
import sys, json, pathlib, math
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import multilang_stats as M, morfessor
from zodiac_variants import units
def go(words, name):
    cnt = Counter(words); m = morfessor.BaselineModel()
    m.load_data([(c, w) for w, c in cnt.items()], count_modifier=lambda x: int(round(math.log(x + 1, 2))) or 1); m.train_batch()
    common = {w for w, c in cnt.items() if c >= 20}; big = Counter(zip(words[:-1], words[1:])); N = len(words)
    joined = split = exp = 0; ex = []
    for w, c in cnt.items():
        s = m.viterbi_segment(w)[0]
        if len(s) == 2 and all(x in common for x in s):
            a, b = s; joined += c; split += big[(a, b)]; exp += cnt[a] * cnt[b] / N; ex.append((w, c, big[(a, b)]))
    ex.sort(key=lambda t: -t[1])
    print(f"{name}: joined A+B tokens {joined}, written as 'A B' {split} (chance from frequencies {exp:.0f}; ratio {split / max(exp, 1e-9):.2f}); split share {split / max(1, split + joined):.2f}")
    return ex
V = [w for w in M.vms_words("own") if "?" not in w]
inv = sorted({u for w in V for u in units(w)}); enc = {u: chr(0x4e00 + i) for i, u in enumerate(inv)}; de = {v: k for k, v in enc.items()}
ex = go(["".join(enc[u] for u in units(w)) for w in V], "Voynich")
print("  examples (joined, count, split count):", [("".join(de[c] for c in w), c, s) for w, c, s in ex[:20]])
C = M.corpora(10 ** 9)
for k in ["Latin (Descartes+Pliny)", "Italian (Dante)", "Old Czech (ces_old)"]:
    e = go([x for x in C[k] if x][:34985], k); print("  examples:", e[:8])
