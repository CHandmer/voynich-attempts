"""Grammar tab (Casey 2026-12-14): fit CP6 once and save its weights; then descriptive ablations on val HALF A
(leave-one-family-out and grouped). Not a scoreboard round: nothing is adopted from this."""
import sys, json, time, pathlib, numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]: lam[g] = 1e-4
CP6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
UNITS = {"NG": ["NG"], "IDX": ["IDX"], "XW": ["XW"], "XW3": ["XW3"], "XP": ["XP"], "XWD": ["XWD"], "XG": ["XG"], "XWA": ["XWA"], "XS": ["XS"], "XB": ["XB"],
         "LENP": ["LENP"], "LP": ["LP"], "LEN": ["LEN"], "LEN2": ["LEN2"], "LW": ["LW", "LWM"], "DIA": ["DIA"], "DIA2": ["DIA2"],
         "PC": ["PC"], "RC": ["RC"], "LC": ["LC"], "PU": ["PU1", "PU2"], "PUL": ["PUL1", "PUL2"], "PU3": ["PU3", "PUL3"]}
FAMILIES = {"inside": ["NG", "IDX"], "prevword": ["XW", "XW3", "XP", "XWD", "XG", "XWA", "XS", "XB", "LENP"], "line": ["LP", "LEN", "LEN2", "LW", "LWM"],
            "dialect": ["DIA", "DIA2"], "memory": ["PC", "RC", "LC", "PU1", "PU2", "PUL1", "PUL2", "PU3", "PUL3"]}
assert sorted(g for u in UNITS.values() for g in u) == sorted(CP6) and sorted(g for f in FAMILIES.values() for g in f) == sorted(CP6)
e = G.stream(P["val"]); spA = [s for s in e[2] if s[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
b0 = np.load(D / "glm_cp6_val_bits.npy"); out = R / "reports/grammar_ablation.json"
res = json.load(open(out)) if out.exists() else {}
if not (D / "glm_cp6_model.pt").exists():
    t = time.time(); b, _, nf, _ = G.run_split(CP6, P, lam, V); m = G.run_split.last
    assert abs(G.per_word(b, spA)[0] - G.per_word(b0, spA)[0]) < 1e-3, "refit differs from saved CP6"
    torch.save(dict(V=V, fid=m.fid, emb=m.emb.weight.detach().cpu(), cw=[w.detach().cpu() for w in m.cw], groups=CP6, lam=lam), D / "glm_cp6_model.pt")
    res["_fit"] = dict(features=nf, seconds=time.time() - t, halfA_bpw=G.per_word(b, spA)[0]); json.dump(res, open(out, "w"), indent=1); print("saved model", res["_fit"], flush=True)
for kind, table in (("family", FAMILIES), ("unit", UNITS)):
    for name, drop in table.items():
        key = f"{kind}:{name}"
        if key in res: continue
        t = time.time(); b, _, nf, _ = G.run_split([g for g in CP6 if g not in drop], P, lam, V)
        res[key] = dict(drop=drop, loss=G.per_word(b, spA)[0] - G.per_word(b0, spA)[0], ci95=G.boot_diff(b0, b, spAX, "X"), seconds=time.time() - t)
        json.dump(res, open(out, "w"), indent=1); print(key, json.dumps(res[key]), flush=True)
