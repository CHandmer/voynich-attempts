"""Advisor checks 2026-12-14 (NOTES): on val half A only.
(1) gap by word class (L/C/P) and by glyph index, word and full tiers; (2) per-word D_word vs D_full; (3) word-tier GLM + LF, + KN, + LF+KN.
-> reports/remainder_tiers_check.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
D = R / "data"; import glm as G
P = G.load(); e = G.stream(P["val"])
tf = {m: np.load(D / f"glm_tier_tf_{m}_val.npy") for m in ("word", "word2", "line")}; tf["full"] = np.load(D / "glm_floor_big4_val.npy")
gl = {t: np.load(D / f"glm_tier_glm_{t}_val.npy") for t in ("word", "word2", "line")}; gl["full"] = np.load(D / "glm_cp5_val_bits.npy")
ok = np.ones(len(tf["full"]), bool)
for v in tf.values(): ok &= ~np.isnan(v)
spA = [s for s in e[2] if s[3] % 2 == 0 and ok[s[0]:s[0] + s[1]].all()]
res = {"n": len(spA)}
def dword(t): return np.array([gl[t][a:a + n].sum() - np.nan_to_num(tf[t])[a:a + n].sum() for a, n, c, pi in spA])
Dw = {t: dword(t) for t in ("word", "word2", "line", "full")}
cls = np.array([c for a, n, c, pi in spA])
res["by_class"] = {t: {c: dict(n=int((cls == c).sum()), gap=float(Dw[t][cls == c].mean()), share=float(Dw[t][cls == c].sum() / Dw[t].sum())) for c in "LCP"} for t in Dw}
def byidx(t):
    acc = {}
    for a, n, c, pi in spA:
        for j in range(n):
            k = min(j, 6) if j < n - 1 else "sep"; acc.setdefault(k, []).append(gl[t][a + j] - tf[t][a + j])
    return {str(k): dict(n=len(v), bits_per_word=float(np.sum(v) / len(spA))) for k, v in sorted(acc.items(), key=lambda x: str(x[0]))}
res["by_index"] = {t: byidx(t) for t in ("word", "full")}
res["corr_Dword_Dfull"] = float(np.corrcoef(Dw["word"], Dw["full"])[0, 1])
res["corr_Dline_Dfull"] = float(np.corrcoef(Dw["line"], Dw["full"])[0, 1])
print(json.dumps(res, indent=0)[:3000], flush=True)
if "--glm" in sys.argv:
    V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "LF", "KN"]: lam.setdefault(g, 1e-4)
    base = ["NG", "IDX", "DIA", "DIA2"]; pw = lambda b: G.per_word(np.nan_to_num(b), spA)[0]; spX = [(a, n, "X", pi) for a, n, c, pi in spA]
    res["word_tier_variants"] = {"base": dict(glm=pw(gl["word"]), gap=pw(gl["word"]) - pw(tf["word"]))}
    for name, extra in (("+LF", ["LF"]), ("+KN", ["KN"]), ("+LF+KN", ["LF", "KN"])):
        f = D / f"glm_tier_glm_word{name.replace('+', '_')}_val.npy"
        if f.exists(): b = np.load(f)
        else: b = G.run_split(base + extra, P, lam, V, ev="val")[0]; np.save(f, b)
        res["word_tier_variants"][name] = dict(glm=pw(b), gap=pw(b) - pw(tf["word"]), gap_ci95=G.boot_diff(np.nan_to_num(tf["word"]), b, spX, "X"))
        print(name, json.dumps(res["word_tier_variants"][name]), flush=True)
json.dump(res, open(R / "reports/remainder_tiers_check.json", "w"), indent=1)
