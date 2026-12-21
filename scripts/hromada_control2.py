"""Frequency-matched grammar control for the Hromada held-out label hits (registered NOTES 2026-12-02 before running; advisor review).
Fixes control 1: label types that also occur in paragraphs are KEPT in the paragraph pool, and each held-out label type is matched on
(length, token-frequency band in the control's own text: 0/1/2-5/6+; for labels, band = their paragraph token count). Pools: VMS paragraph
word types (Takahashi P* lines), Timm-port words, Gemini words (band = own-text count; band 0 impossible there, nearest band used).
1,000 matched draws each. Rule: 'labels are a distinct word-shape class' survives only if the label hit share exceeds the 97.5th percentile
of EVERY control; otherwise the transfer is plain Voynich word grammar."""
import sys, json, random, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
from vms.ivtff import parse
import hromada_test as H, info_ledger as IL
ok = lambda w: w and set(w) <= set(H.EVA) and w not in H.cal
band = lambda n: 0 if n == 0 else 1 if n == 1 else 2 if n <= 5 else 3
pc = Counter(w for l in parse(R / "data/raw/IT2a-n.txt") if l.ltype.startswith("P") for w in l.words if ok(w))
tc = Counter()
for f in sorted((R / "data/timm_port").glob("*_35k.txt")): tc.update(w for l in open(f) if not l.startswith("#") for w in l.split() if ok(w))
gc = Counter(w for _, _, ls in IL.get("gen:Gemini") for ws, _, _ in ls for w in ws if ok(w))
lab_cells = Counter((len(w), band(pc[w])) for w in H.held)
res = {"label_cells": {f"{a},{b}": n for (a, b), n in lab_cells.items()}}
for name, key in H.KEYS.items():
    m = dict(zip(H.EVA, key)); hit = lambda w: "".join(m.get(c, c) for c in w[::-1]) in H.crib
    lab = float(np.mean([hit(w) for w in H.held])); r = dict(labels=lab)
    for cname, cnt in (("VMS paragraph words", pc), ("Timm port words", tc), ("Gemini generator words", gc)):
        cell = defaultdict(list)
        for w, n in cnt.items(): cell[(len(w), band(n))].append(w)
        rng = random.Random(2); sh = []
        for _ in range(1000):
            s = []
            for (L, b), n in lab_cells.items():
                src = cell.get((L, b)) or min((v for k, v in cell.items() if k[0] == L and v), key=len, default=None) or cell[min(cell, key=lambda k: abs(k[0] - L) + abs(k[1] - b))]
                if not cell.get((L, b)):
                    alts = [k for k in cell if k[0] == L]; src = cell[min(alts, key=lambda k: abs(k[1] - b))] if alts else src
                s += [rng.choice(src) for _ in range(n)]
            sh.append(np.mean([hit(w) for w in s]))
        r[cname] = dict(mean=float(np.mean(sh)), p975=float(np.percentile(sh, 97.5)), p=float(np.mean([x >= lab for x in sh])))
    r["label_class_survives"] = bool(all(lab > r[c]["p975"] for c in ("VMS paragraph words", "Timm port words", "Gemini generator words")))
    res[name] = r; print(name, json.dumps(r), flush=True)
json.dump(res, open(R / "data/out_hromada_control2.json", "w"), indent=1)
