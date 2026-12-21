"""Registered 2026-12-14 (NOTES): like-for-like context tiers, big4-config transformers (word/word2/line masks) vs GLM tiers.
python -I remainder_tiers.py tf     -> data/glm_tier_tf_{mode}_val.npy (+ per-seed)   [GPU]
python -I remainder_tiers.py glm    -> data/glm_tier_glm_{tier}_val.npy               [GPU]
python -I remainder_tiers.py report -> reports/remainder_tiers.json (val half A only)"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
D = R / "data"
TIERS = {"word": ["NG", "IDX", "DIA", "DIA2"]}
TIERS["word2"] = TIERS["word"] + ["XW", "XP", "XS", "XB", "XW3", "LENP", "XG", "XWA", "XWD"]
TIERS["line"] = TIERS["word2"] + ["LP", "LEN", "LEN2", "LC", "PUL1", "PUL2"]
if sys.argv[1] == "tf":
    import context_split as CS, dialect_label as DL
    from vms.streams import vms
    CS.THROTTLE = CS.THROTTLE or 0.03
    ref = vms(); d = DL.streams(); lab = {k: d[k][1] for k in ("train", "val", "test")}
    for mode in ("word", "word2", "line"):
        f = D / f"glm_tier_tf_{mode}_val.npy"
        if f.exists(): continue
        Pp = []
        for s in range(4):
            fs = D / f"glm_tier_tf_{mode}_val_s{s}.npy"
            if fs.exists(): Pp.append(2.0 ** -np.load(fs)); continue
            r = CS.run(ref["train"], ref["test"], ref["val"], 10 + s, mode, per_char=True, labs=(lab["train"], lab["test"], lab["val"]), d=256, L=6)
            np.save(fs, r["per_char"]); Pp.append(2.0 ** -r["per_char"]); print(mode, "seed", s, round(r["test"], 4), flush=True)
        np.save(f, -np.log2(np.mean(Pp, axis=0))); print(mode, "ensemble saved", flush=True)
if sys.argv[1] == "glm":
    import glm as G
    P = G.load(); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA"]: lam[g] = 1e-4
    for t, groups in TIERS.items():
        f = D / f"glm_tier_glm_{t}_val.npy"
        if f.exists(): continue
        b, _, nf, _ = G.run_split(groups, P, lam, V, ev="val"); np.save(f, b); print("glm", t, nf, flush=True)
if sys.argv[1] == "report":
    import glm as G
    P = G.load(); e = G.stream(P["val"])
    tf = {m: np.load(D / f"glm_tier_tf_{m}_val.npy") for m in ("word", "word2", "line")}; tf["full"] = np.load(D / "glm_floor_big4_val.npy")
    gl = {t: np.load(D / f"glm_tier_glm_{t}_val.npy") for t in TIERS}; gl["full"] = np.load(D / "glm_cp5_val_bits.npy")
    ok = np.ones(len(tf["full"]), bool)
    for v in tf.values(): ok &= ~np.isnan(v)
    spA = [s for s in e[2] if s[3] % 2 == 0 and ok[s[0]:s[0] + s[1]].all()]; spX = [(a, n, "X", pi) for a, n, c, pi in spA]   # val half A, words scored by every tier
    pw = lambda b: G.per_word(np.nan_to_num(b), spA)[0]
    res = {"words_halfA": len(spA)}
    for t in ("word", "word2", "line", "full"):
        seeds = [D / f"glm_tier_tf_{t}_val_s{s}.npy" for s in range(4)]
        sing = float(np.mean([pw(np.load(x)) for x in seeds])) if all(x.exists() for x in seeds) else None
        res[t] = dict(glm=pw(gl[t]), tf_ens=pw(tf[t]), tf_single_mean=sing, gap=pw(gl[t]) - pw(tf[t]), gap_ci95=G.boot_diff(np.nan_to_num(tf[t]), gl[t], spX, "X"))
        print(t, json.dumps(res[t]), flush=True)
    gf = res["full"]["gap"]; gw = res["word"]["gap"]; steps = {"word->word2": res["word2"]["gap"] - gw, "word2->line": res["line"]["gap"] - res["word2"]["gap"], "line->full": gf - res["line"]["gap"]}
    res["steps"] = steps
    res["verdict"] = ("same inputs, better function" if gw >= 0.75 * gf else
                      next((f"lead opens at {k}" for k, v in steps.items() if k != "line->full" and v >= 0.5 * gf), "spread across tiers"))
    print(json.dumps(steps), res["verdict"]); json.dump(res, open(R / "reports/remainder_tiers.json", "w"), indent=1, default=float)
