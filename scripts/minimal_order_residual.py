"""Descriptive, post-hoc: which top-50 word pairs carry the S9 dependency NOT explained by the minimal model (M3)?
Fit on all pages (descriptive only), generate 20 M3 reorderings, compare adjacent-pair counts. -> data/out_minimal_order_residual.json"""
import sys, json, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import minimal_order_model as MM
P = MM.OWN; m = MM.calibrate(P, MM.fit(P)); top = {w for w, _ in Counter(x for v in P.values() for l in v for x in l).most_common(50)}
def pairs(PP):
    c = Counter()
    for v in PP.values():
        for l in v:
            for a, b in zip(l, l[1:]):
                if a in top and b in top: c[(a, b)] += 1
    return c
obs = pairs(P); gen = Counter(); G = 20
for s in range(G): gen.update(pairs(MM.generate(P, m, True, True, 500 + s)))
rows = []
for k in set(obs) | set(gen):
    e = gen[k] / G; o = obs[k]; z = (o - e) / np.sqrt(e + 1); rows.append((k, o, e, z))
rows.sort(key=lambda r: -r[3]); out = dict(over=[(f"{a} {b}", o, round(e, 1), round(z, 1)) for (a, b), o, e, z in rows[:25]],
                                         under=[(f"{a} {b}", o, round(e, 1), round(z, 1)) for (a, b), o, e, z in rows[-15:]])
same_over = sum(o - e for (a, b), o, e, z in rows if a == b); tot_over = sum(max(0, o - e) for _, o, e, _ in rows)
out["same_word_excess"] = same_over; out["total_positive_excess"] = tot_over
json.dump(out, open(D / "out_minimal_order_residual.json", "w"), indent=1)
print("OVER-represented vs M3 (pair, observed, expected, z):"); [print("  ", r) for r in out["over"]]
print("UNDER-represented:"); [print("  ", r) for r in out["under"]]
print("same-word pair excess", round(same_over, 1), "of total positive excess", round(tot_over, 1))
