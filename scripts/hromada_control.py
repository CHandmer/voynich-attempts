"""Grammar control for the Hromada key transfer (registered NOTES 2026-12-02 after the held-out pass, before this run).
'Labels are names' predicts held-out LABEL types hit the crib more than non-label Voynich-shaped words. Compare the held-out label hit share
(types) with: (a) VMS paragraph word types (Takahashi P* lines, not labels, not in calendar, 19-letter only), (b) Timm-port generator word types
(VMS-grammar mimic), (c) Gemini generator word types. Each comparison set is subsampled to the held-out labels' length distribution
(1,000 draws of the same number of types). Names reading survives only if the label share exceeds the 97.5th percentile of EVERY control."""
import sys, json, random, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.ivtff import parse
import hromada_test as H
def types_from_lines(lines): return {w for l in lines for w in l if w and set(w) <= set(H.EVA) and w not in H.cal}
para = types_from_lines([l.words for l in parse(R / "data/raw/IT2a-n.txt") if l.ltype.startswith("P")]) - set(H.held)
timm = set()
for f in sorted((R / "data/timm_port").glob("*_35k.txt")): timm |= types_from_lines([l.split() for l in open(f) if not l.startswith("#")])
import info_ledger as IL
gem = types_from_lines([ws for _, _, ls in IL.get("gen:Gemini") for ws, _, _ in ls])
L = Counter(len(w) for w in H.held); res = {"n_labels": len(H.held)}
for name, key in H.KEYS.items():
    m = dict(zip(H.EVA, key)); hit = lambda w: "".join(m.get(c, c) for c in w[::-1]) in H.crib
    lab = float(np.mean([hit(w) for w in H.held])); r = dict(labels=lab)
    for cname, pool in (("VMS paragraph words", para), ("Timm port words", timm), ("Gemini generator words", gem)):
        by = defaultdict(list)
        for w in pool: by[len(w)].append(w)
        rng = random.Random(1); sh = []
        for _ in range(1000):
            s = []
            for k, n in L.items():
                src = by.get(k) or by[min(by, key=lambda x: abs(x - k))]; s += [rng.choice(src) for _ in range(n)]
            sh.append(np.mean([hit(w) for w in s]))
        r[cname] = dict(mean=float(np.mean(sh)), p975=float(np.percentile(sh, 97.5)), pool=len(pool), p=float(np.mean([x >= lab for x in sh])))
    r["names_reading_survives"] = bool(all(lab > r[c]["p975"] for c in ("VMS paragraph words", "Timm port words", "Gemini generator words")))
    res[name] = r; print(name, json.dumps(r), flush=True)
json.dump(res, open(R / "data/out_hromada_control.json", "w"), indent=1)
