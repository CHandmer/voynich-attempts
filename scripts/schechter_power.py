"""Dose-response power check for the glossary word-order test (advisor 2026-12-02; registered before running). Latin herbal (not in the LM):
relabel a fraction f of its word TYPES at random (each chosen type replaced by a random other herbal type of similar frequency, consistently),
then S vs 200 within-line shuffles, as in schechter_test. f = 0, 0.25, 0.5, 0.75, 0.9. Reports the largest f still detected (S > p99)."""
import sys, re, random, pathlib, json, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts")]
import schechter_test_lib as T
herb = re.findall(r"[^\W\d_]+", open(R / "data/corpora/medieval/lat_med_herbal.txt", encoding="utf-8").read().lower())[:35000]
fq = Counter(herb); types = sorted(fq, key=lambda w: -fq[w]); rng = random.Random(0); out = {}
for f in (0.0, 0.25, 0.5, 0.75, 0.9):
    sel = set(rng.sample(types, int(f * len(types)))); mp = {}
    for i, w in enumerate(types):
        if w in sel: lo, hi = max(0, i - 25), min(len(types), i + 25); mp[w] = types[rng.randrange(lo, hi)]
    t = [mp.get(w, w) for w in herb]; hl = [t[i:i + 9] for i in range(0, len(t), 9)]
    s0 = T.S(hl)[0]; sh = [T.S([rng.sample(l, len(l)) for l in hl])[0] for _ in range(200)]; p99 = float(np.percentile(sh, 99))
    out[f] = dict(S=s0, shuffle_p99=p99, detected=bool(s0 > p99)); print(f, json.dumps(out[f]), flush=True)
json.dump(out, open(R / "data/out_schechter_power.json", "w"), indent=1)
