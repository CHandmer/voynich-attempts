"""Deeper look at a v0 eval JSON: space-error share from raw counts, per-line CER distribution, and whether
hapax words are read from the ink or snapped to common words. Usage: ocr_error_analysis.py EVALJSON"""
import sys, json, pathlib, difflib
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.ivtff import parse, words
from eval_ocr import lev_align
E = json.load(open(sys.argv[1])); freq = Counter(words(parse(R / "data/raw/ZL3b-n.txt")))
chars = err = gerr = 0; per = []
hap = dict(n=0, exact=0, to_common=0, to_other_known=0, novel=0)
for l in E["lines"]:
    ref, hyp = l["ref"], l["hyp"]
    e, _ = lev_align(ref, hyp); eg, _ = lev_align(ref.replace(" ", ""), hyp.replace(" ", ""))
    chars += len(ref); err += e; gerr += eg; per.append(e / max(len(ref), 1))
    rw, hw = ref.split(), hyp.split()
    sm = difflib.SequenceMatcher(a=rw, b=hw, autojunk=False)
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        for k in range(a0, a1):
            w = rw[k]
            if freq.get(w, 0) > 1: continue
            hap["n"] += 1
            if op == "equal": hap["exact"] += 1; continue
            if op == "replace" and a1 - a0 == b1 - b0:
                h = hw[b0 + k - a0]; f = freq.get(h, 0)
                if f >= 6: hap["to_common"] += 1
                elif f >= 1: hap["to_other_known"] += 1
                else: hap["novel"] += 1
            else: hap["novel"] += 1
# baseline: how often are ZL hapaxes one edit from a common (>=6) word?
common = [w for w, c in freq.items() if c >= 6]
def near(w):
    return any(abs(len(c) - len(w)) <= 1 and lev_align(w, c)[0] <= 1 for c in common)
hx = [w for w in set(w for l in E["lines"] for w in l["ref"].split()) if freq.get(w, 0) <= 1]
out = dict(space_share_pts=(err - gerr) / chars, CER=err / chars, median_line_CER=float(np.median(per)),
           p90_line_CER=float(np.percentile(per, 90)), hapax=hap, hapax_exact_rate=hap["exact"] / max(hap["n"], 1),
           hapax_to_common_rate=hap["to_common"] / max(hap["n"], 1), hapax_within1_of_common=float(np.mean([near(w) for w in hx])), n_hapax_types=len(hx))
print(json.dumps(out, indent=1)); json.dump(out, open(sys.argv[1].replace(".json", "_analysis.json"), "w"), indent=1)
