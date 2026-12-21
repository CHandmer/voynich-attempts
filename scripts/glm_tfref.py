"""Transformer reference for the GLM scoreboard (NOTES 2026-12-02): dialect-labelled full-context transformer (context_split.run,
as in gap_attrib2), 2 seeds, per-character bits on exactly the GLM/vms.streams strings.
  test: trained on train, early-stopped on val (as gap_attrib2) -> data/glm_tf_test.npy
  val:  trained on train, early-stopped on test (val is then scored; test is used for stopping only)  -> data/glm_tf_val.npy
Positions the strided evaluator leaves unscored are NaN; the scoreboard compares both models on the positions scored here."""
import sys, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import context_split as CS, dialect_label as DL
from vms.streams import vms
CS.THROTTLE = CS.THROTTLE or 0.03   # shared GPU duty cycle; checked with nvidia-smi pmon (<= 50% SM)
ref = vms(); d = DL.streams(); lab = {k: d[k][1] for k in ("train", "val", "test")}
for ev, stop in (("test", "val"), ("val", "test")):
    rs = [CS.run(ref["train"], ref[stop], ref[ev], s, "full", per_char=True, labs=(lab["train"], lab[stop], lab[ev])) for s in range(2)]
    pc = np.nanmean([r["per_char"] for r in rs], axis=0); np.save(R / f"data/glm_tf_{ev}.npy", pc)
    print(ev, "seeds", [round(r["test"], 4) for r in rs], "mean bits/char on scored positions", round(float(np.nanmean(pc)), 4), "total", round(float(np.nansum(pc))), flush=True)
