"""Context tiers (registered NOTES 2026-12-02): black box word -> word2 -> line -> full against named groups at the same tier, val.
Named tiers: spell = NG+IDX+DIA+LF; +prev word = XW, XP; +line = LP, LEN; +beyond (page/recent lines) = PC, RC. -> data/out_glm_tiers.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import glm as G
D = R / "data"; P = G.load(); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
CP4 = "--cp4" in sys.argv
lam = json.load(open(D / ("out_glm_bundle10.json" if CP4 else "out_glm_lamtune.json")))["lam"]
T = [("spell", ["NG", "IDX", "DIA", "LF"]), ("prev", ["XW", "XP"]), ("line", ["LP", "LEN"]), ("beyond", ["PC", "RC"])]
if CP4: T = [("spell", ["NG", "IDX", "DIA", "LF", "DIA2"]), ("prev", ["XW", "XP", "XS", "XB", "XWD", "XW3", "LENP"]), ("line", ["LP", "LEN", "LEN2", "LC"]), ("beyond", ["PC", "RC", "PU1", "PU2"])]
nb = {}; g = []
for name, add in T:
    g = g + add; b, e, _, _ = G.run_split(g, P, lam, V); nb[name] = b.astype(np.float64); print("named", name, G.per_word(b, e[2])[0], flush=True)
    if CP4: np.save(D / f"glm_tier_cp4_{name}_val.npy", b.astype(np.float32))
tb = {k: np.load(D / f"glm_floor_{f}_val.npy").astype(np.float64) for k, f in [("spell", "word4"), ("prev", "word24"), ("line", "line4"), ("beyond", "big4")]}
ok = np.ones(len(e[0]), bool)
for v in tb.values(): ok &= ~np.isnan(v)
sp = [s for s in e[2] if ok[s[0]:s[0] + s[1]].all()]; pw = lambda b: float(sum(b[a:a + n].sum() for a, n, c, pi in sp) / len(sp))
res = {"words": len(sp)}; names = [t[0] for t in T]
for i, k in enumerate(names):
    res[k] = dict(named=pw(nb[k]), tf=pw(tb[k]), gap=pw(nb[k]) - pw(tb[k]))
    if i: res[k].update(tf_tier_gain=pw(tb[names[i - 1]]) - pw(tb[k]), named_tier_gain=pw(nb[names[i - 1]]) - pw(nb[k]), unnamed=(pw(tb[names[i - 1]]) - pw(tb[k])) - (pw(nb[names[i - 1]]) - pw(nb[k])))
    print(k, json.dumps({a: round(b, 3) for a, b in res[k].items()}), flush=True)
json.dump(res, open(D / ("out_glm_tiers_cp4.json" if CP4 else "out_glm_tiers.json"), "w"), indent=1)
