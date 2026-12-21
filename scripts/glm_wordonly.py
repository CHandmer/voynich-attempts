"""Spelling vs context decomposition of the plateau gap (registered NOTES 2026-12-02): big4-size transformer restricted to the
current word (mode 'word'), dialect label aligned to the predicted char, 4 seeds, val (early-stopped on test). -> data/glm_floor_word4_val.npy"""
import sys, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import context_split as CS, glm as G
from vms.streams import vms
CS.THROTTLE = CS.THROTTLE or 0.05
ref = vms(); P = G.load(); D = R / "data"
def labels(pages):
    return "".join(str(lab) * sum(len(w) + 1 for w in ws) for f, ls in pages for ws, pst, lab in ls)
lab = {k: labels(P[k]) for k in P}; lab = {k: v[1:] + v[-1:] for k, v in lab.items()}
for k in lab: assert len(lab[k]) == len(ref[k]), k
MODE = sys.argv[1] if len(sys.argv) > 1 else "word"; TAG = {"word": "word4", "word2": "word24", "line": "line4"}[MODE]; S0 = {"word": 40, "word2": 50, "line": 60}[MODE]
Pr = []
for s in range(4):
    r = CS.run(ref["train"], ref["test"], ref["val"], S0 + s, MODE, per_char=True, labs=(lab["train"], lab["test"], lab["val"]), d=256, L=6, ctx=256)
    Pr.append(2.0 ** -r["per_char"]); print(TAG, "val seed", s, round(r["test"], 4), flush=True)
ens = -np.log2(np.mean(Pr, axis=0)); np.save(D / f"glm_floor_{TAG}_val.npy", ens); print(TAG, "val ensemble bits/char", round(float(np.nanmean(ens)), 4), flush=True)
