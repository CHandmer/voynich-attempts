"""Descriptive (Casey 2026-11-19: "are any follows absolutely forbidden?"). Within-word glyph pairs (EVA letters; benches split as EVA does, and
also with ch/sh/cth/ckh/cph/cfh as units) whose expected count under independence of position-matched marginals is large but observed is ~0.
Expected E(a,b) = (count of a as non-final) * (count of b as non-initial) / (number of within-word pairs). Own OCR (35k words) and ZL (external).
Languages for comparison. -> data/out_forbidden_pairs.json"""
import sys, json, pathlib
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
import multilang_stats as MS, glyph_inventory_entropy as GIE
def analyse(ws, units=None, min_exp=30):
    seqs = [GIE.tok(w, units) if units else list(w) for w in ws]
    P = Counter((s[i], s[i + 1]) for s in seqs for i in range(len(s) - 1)); n = sum(P.values())
    left = Counter(a for a, _ in P.elements()); right = Counter(b for _, b in P.elements())
    rows = []
    for a in left:
        for b in right:
            e = left[a] * right[b] / n
            if e >= min_exp: rows.append((a, b, P[(a, b)], e))
    zero = sorted([r for r in rows if r[2] == 0], key=lambda r: -r[3]); near = sorted([r for r in rows if 0 < r[2] <= 0.01 * r[3]], key=lambda r: -r[3])
    return dict(n_pairs_tested=len(rows), zero=[(a, b, round(e)) for a, b, _, e in zero], near_zero=[(a, b, o, round(e)) for a, b, o, e in near],
                frac_zero=len(zero) / max(1, len(rows)), frac_rare=(len(zero) + len(near)) / max(1, len(rows)))
import word_order_test as W
texts = {"VMS own OCR": MS.vms_words("own"), "VMS ZL": [w for _, ls in W.vms_lines() for l in ls for w in l]}
for name, ws in MS.corpora(35000).items():
    if name in ("Latin (Descartes+Pliny)", "Italian (Dante)", "German (Faust)", "English (KJV)", "Finnish (folk-poetry language) (fin)"): texts[name] = ws[:35000]
out = {}
for name, ws in texts.items():
    r = analyse(ws); out[name] = r
    print(f"\n{name}: {r['n_pairs_tested']} pairs expected >= 30; never seen: {len(r['zero'])} ({r['frac_zero']:.0%}); seen <= 1% of expected: {len(r['near_zero'])}")
    print("  never:", " ".join(f"{a}{b}({e})" for a, b, e in r["zero"][:30]))
    print("  ~never:", " ".join(f"{a}{b}({o}/{e})" for a, b, o, e in r["near_zero"][:20]))
for name in ("VMS own OCR", "VMS ZL"):
    ws = texts[name]; r = analyse(ws, GIE.UNITS["T1"]); out[name + " (bench units)"] = r
    print(f"\n{name} with benches as units: {r['n_pairs_tested']} pairs; never {len(r['zero'])} ({r['frac_zero']:.0%}); near-never {len(r['near_zero'])}")
    print("  never:", " ".join(f"{a}+{b}({e})" for a, b, e in r["zero"][:30]))
json.dump(out, open(R / "data/out_forbidden_pairs.json", "w"), indent=1)
