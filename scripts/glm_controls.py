"""Per-group control columns owed by the GLM pre-registration (NOTES 2026-12-02): each named group's first-in gain (over NG+IDX) and
the full model's gain, on Latin Bible (wrapped), Maerlant verse, Timm's and Gemini's generators, and the VMS under the same page split
(page index mod 7: 3 -> test, 6 -> val, else train). Generator-like or language-like at these sizes? -> data/out_glm_controls.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL, glm as G
D = R / "data"; GROUPS = ["XW", "XP", "LP", "LEN", "PC", "RC"]
def split(pages):
    out = {"train": [], "val": [], "test": []}
    for i, (p, s, ls) in enumerate(pages):
        ls2 = [(list(ws), bool(ps), 2) for ws, ps, _ in ls if ws]
        if ls2: out["test" if i % 7 == 3 else "val" if i % 7 == 6 else "train"].append((p, ls2))
    return out
res = {}
for name in ["VMS", "wrap:bible:Latin", "verse:Maerlant", "gen:Timm", "gen:Gemini"]:
    P = split(IL.get(name)); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0])); r = {}
    b0, e, _, _ = G.run_split(["NG", "IDX"], P, 1e-5, V, ev="test"); r["base"] = G.per_word(b0, e[2])[0]
    for g in GROUPS:
        b, _, _, _ = G.run_split(["NG", "IDX", g], P, 1e-5, V, ev="test"); r["first " + g] = r["base"] - G.per_word(b, e[2])[0]
    b, _, _, _ = G.run_split(["NG", "IDX"] + GROUPS, P, 1e-5, V, ev="test"); r["full gain"] = r["base"] - G.per_word(b, e[2])[0]; r["words"] = len(e[2])
    res[name] = r; print(name, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
json.dump(res, open(D / "out_glm_controls.json", "w"), indent=1)
