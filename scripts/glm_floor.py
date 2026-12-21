"""Floor check (NOTES 2026-12-02): stronger black boxes on the scoreboard positions. Per-character true-char probabilities are
averaged across seeds (a valid mixture). -> data/out_glm_floor.json, data/glm_floor_{cfg}_{split}.npy (bits per char, NaN unscored)"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import context_split as CS, dialect_label as DL
from vms.streams import vms
CS.THROTTLE = CS.THROTTLE or 0.03
ref = vms(); d = DL.streams(); lab = {k: d[k][1] for k in ("train", "val", "test")}; D = R / "data"
CFG = {"ref4": dict(d=192, L=4), "big4": dict(d=256, L=6)}
for name, kw in CFG.items():
    for ev, stop in (("test", "val"), ("val", "test")):
        f = D / f"glm_floor_{name}_{ev}.npy"
        if f.exists(): continue
        P = []
        for s in range(4):
            r = CS.run(ref["train"], ref[stop], ref[ev], 10 + s, "full", per_char=True, labs=(lab["train"], lab[stop], lab[ev]), **kw)
            P.append(2.0 ** -r["per_char"]); print(name, ev, "seed", s, round(r["test"], 4), flush=True)
        ens = -np.log2(np.mean(P, axis=0)); np.save(f, ens); print(name, ev, "ensemble bits/char", round(float(np.nanmean(ens)), 4), flush=True)
