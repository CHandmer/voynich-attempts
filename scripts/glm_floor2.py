"""Like-for-like floor (NOTES 2026-12-02): big4 transformer ensemble given the named model's inputs (dialect x paragraph-first x
page-first labels; 1,024-character context). -> data/glm_floor_l4l_{test,val}.npy"""
import sys, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import context_split as CS, glm as G
from vms.streams import vms
CS.THROTTLE = CS.THROTTLE or 0.03
ref = vms(); P = G.load(); D = R / "data"
def labels(pages):
    out = []
    for pi, (f, ls) in enumerate(pages):
        for li, (ws, pst, lab) in enumerate(ls):
            v = lab + 3 * int(pst) + 6 * int(li == 0); out.append(np.base_repr(v, 36).lower() * (sum(len(w) + 1 for w in ws)))
    return "".join(out)
lab = {k: labels(P[k]) for k in P}
# --shift (advisor 2026-12-02): the label added at position t belongs to the INPUT char t, but predicts char t+1, so a line's first
# glyph was predicted under the previous line's label. Shift so position t carries the label of the char being predicted.
SHIFT = "--shift" in sys.argv
if SHIFT: lab = {k: v[1:] + v[-1:] for k, v in lab.items()}
for k in lab: assert len(lab[k]) == len(ref[k]), k
CTX = 256 if "--ctx" in sys.argv and sys.argv[sys.argv.index("--ctx") + 1] == "256" else 1024; TAG = ("l4l256" if CTX == 256 else "l4l") + ("s" if SHIFT else ""); SEED0 = 30 if CTX == 256 else 20
NSEED = int(sys.argv[sys.argv.index("--seeds") + 1]) if "--seeds" in sys.argv else 4
ORDER = (("val", "test"), ("test", "val")) if SHIFT else (("test", "val"), ("val", "test"))
for ev, stop in ORDER:
    f = D / f"glm_floor_{TAG}_{ev}.npy"
    if f.exists(): continue
    Pr = []
    for s in range(NSEED):
        r = CS.run(ref["train"], ref[stop], ref[ev], SEED0 + s, "full", per_char=True, labs=(lab["train"], lab[stop], lab[ev]), d=256, L=6, ctx=CTX)
        Pr.append(2.0 ** -r["per_char"]); print(TAG, ev, "seed", s, round(r["test"], 4), flush=True)
    ens = -np.log2(np.mean(Pr, axis=0)); np.save(f, ens); print(TAG, ev, "ensemble bits/char", round(float(np.nanmean(ens)), 4), flush=True)
