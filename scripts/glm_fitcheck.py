"""Fit diagnosis (2026-12-14, NOTES): CP6 vs CP6+PALT at 400 and 1200 Adam steps; train and val-half-A bits/word. -> reports/glm_fitcheck.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import os; os.environ["GLM_TRAINBITS"] = "1"
import glm as G
D = R / "data"; P = G.load(); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM", "PALT-cs", "PALT-kt"]: lam[g] = 1e-4
cp6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
tr = G.stream(P["train"]); ev = G.stream(P["val"]); spA = [s for s in ev[2] if s[3] % 2 == 0]
res = {}
for steps in (400, 1200):
    for name, extra in (("CP6", []), ("CP6+PALT", ["PALT"])):
        b, _, nf, _ = G.run_split(cp6 + extra, P, lam, V, steps=steps); bt, sptr = G.run_split.last_train
        res[f"{name}@{steps}"] = dict(val_halfA=G.per_word(b, spA)[0], train=G.per_word(bt, sptr)[0])
        print(name, steps, json.dumps(res[f"{name}@{steps}"]), flush=True)
json.dump(res, open(R / "reports/glm_fitcheck.json", "w"), indent=1)
