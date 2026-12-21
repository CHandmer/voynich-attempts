"""Registered 2026-12-06 (NOTES): lag-1 vs lag-2 on interior text for W3/W4/W6/W8 (line null over the full interior line, then split)."""
import sys, random, json, pickle, pathlib, math
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts")]
import census as C
ROW = {r["id"]: r for r in C.ROWS}
def interior(P): return [C.cp(p, [l[1:-1] for l in p["lines"] if len(l) >= 4]) for p in P]
def split2(P): return [C.cp(p, [s for l in p["lines"] for s in (l[0::2], l[1::2]) if len(s) >= 2]) for p in P]
D = {}
def run(name, P, k=20):
    C.set_text_class(name.split(" ")[0]); Pi = interior(P); res = {}
    for rid in ("W3", "W4", "W6", "W8"):
        f = ROW[rid]["f"]
        s1 = C.summarise(C.terms(dict(f=f, null="line"), Pi, random.Random(1), k))
        s2 = C.summarise(C.terms(dict(f=lambda Q, f=f: f(split2(Q)), null="line"), Pi, random.Random(1), k))
        d = s1["E"] - s2["E"]; se = math.hypot(s1["se"], s2["se"])
        v = "adjacency" if (d > 3 * se and s2["E"] < 0.5 * s1["E"]) else "drift" if s2["E"] >= 0.7 * s1["E"] else "mixed"
        res[rid] = dict(lag1=round(s1["E"], 4), se1=round(s1["se"], 4), lag2=round(s2["E"], 4), se2=round(s2["se"], 4), diff_z=round(d / se, 1), verdict=v)
    D[name] = res; print(name, res, flush=True)
run("VMS", C.vms_pages("ZL")); run("Takahashi", C.vms_pages("T"))
T = pickle.load(open(C.CACHE, "rb")); run("DMark:301", T["DMark:301"])
json.dump(D, open(R / "reports/w_interior_lag2.json", "w"), indent=1)
