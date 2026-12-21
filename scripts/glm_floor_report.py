"""Floor check report (NOTES 2026-12-02): restate the checkpoint-2 gap against the strongest pure black box, and step (c),
black box + named interpolation (a chosen on val). -> data/out_glm_floor.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
gs = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]; out = {}
gv = np.load(D / "glm_cp2_val_bits.npy"); gt, et, _, _ = G.run_split(gs, P, 1e-5, V, ev="test"); ev = G.stream(P["val"])
ref = {s: np.load(D / f"glm_tf_{s}.npy") for s in ("val", "test")}
CFGS = ("ref4", "big4", "l4l", "l4l256", "l4l256s")
for cfg in CFGS:
    for s, g, e in (("val", gv, ev), ("test", gt, et)):
        tf = np.load(D / f"glm_floor_{cfg}_{s}.npy"); out[f"{cfg} {s}"] = G.compare(g, tf, e[2]); r = out[f"{cfg} {s}"]
        print(cfg, s, "floor bpw %.3f named %.3f gap %.3f CI %s by_class %s" % (r["tf_bpw"], r["glm_bpw"], r["gap_bpw"], [round(x, 3) for x in r["gap_ci95"]], {k: round(v, 3) if isinstance(v, float) else v for k, v in r.get("by_class", {}).items()}), flush=True)
best = min(CFGS, key=lambda c: out[f"{c} val"]["tf_bpw"]); out["best_pure"] = best
tv, tt = np.load(D / f"glm_floor_{best}_val.npy"), np.load(D / f"glm_floor_{best}_test.npy")
def mix(a, tf, g): return -np.log2(a * 2.0 ** -tf + (1 - a) * 2.0 ** -g)
ok = ~np.isnan(tv); grid = np.linspace(0, 1, 21); vals = [float(np.mean(mix(a, tv[ok], gv[ok]))) for a in grid]; a = float(grid[int(np.argmin(vals))])
mt = mix(a, np.nan_to_num(tt), gt); mt[np.isnan(tt)] = np.nan
out["interp"] = dict(a=a, test=G.compare(gt, mt, et[2]), val_bpc=min(vals))
print("interp a", a, "test floor bpw %.3f (named %.3f gap %.3f)" % (out["interp"]["test"]["tf_bpw"], out["interp"]["test"]["glm_bpw"], out["interp"]["test"]["gap_bpw"]), flush=True)
json.dump(out, open(D / "out_glm_floor.json", "w"), indent=1)
