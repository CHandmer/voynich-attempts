import json, pathlib, collections
R = pathlib.Path(__file__).resolve().parents[1]; D = json.load(open(R / "reports/dstream_raw.json")); S = D["scored"]
POS = ["W3", "W4", "W6", "W8", "W5pp"]; NUL = ["W1", "W2", "W7", "W9", "W9b"]
V, T = S["VMS held"], S["Tak held"]
s = {r: max(V[r][1], abs(V[r][0] - T[r][0])) for r in POS + NUL}
def grade(x, ref=V, rows=POS):
    m = {r: abs(x[r][0] - ref[r][0]) <= 2 * s[r] for r in rows if r in x}
    over = [r for r in NUL if r in x and x[r][0] > ref[r][0] + 2 * s[r]]
    return ("MATCH" if all(m.values()) and not over else "PARTIAL" if sum(m.values()) >= len(m) / 2 else "MISS"), [r for r in m if not m[r]], over
out = {"floor": s, "vms_held": {r: V[r][0] for r in POS + NUL}, "tak_held": {r: T[r][0] for r in POS + NUL}, "texts": {}}
cnt = collections.defaultdict(collections.Counter)
for k, x in S.items():
    if k.startswith(("VMS", "Tak", "Latin held", "LatinStream")): continue
    g = grade(x); out["texts"][k] = dict(verdict=g[0], missed=g[1], overshoot=g[2], vals={r: x[r][0] for r in POS + NUL if r in x}); cnt[k.split(":")[0]][g[0]] += 1
L = S["Latin held"]; lw = {k: S[k]["W9"][0] for k in S if k.startswith("LatinStream")}
lfail = sum(abs(v - L["W9"][0]) > 2 * L["W9"][1] for v in lw.values())
out["latin_control"] = dict(latin_W9=L["W9"], stream_W9=lw, fails=lfail, ok=lfail >= 3)
nm = cnt["Dstream"]["MATCH"]
out["verdict"] = "VOID (Latin control)" if not out["latin_control"]["ok"] else ("MATCH" if nm >= 3 else "MISS")
out["counts"] = {k: dict(v) for k, v in cnt.items()}; out["model"] = D["model"]; out["latin_model"] = D["latin_model"]
json.dump(out, open(R / "reports/dstream.json", "w"), indent=1)
print("VERDICT", out["verdict"], out["counts"]); print("latin", out["latin_control"])
print("%-14s" % "row", *["%8s" % r for r in POS + NUL])
print("%-14s" % "VMS held", *["%8.4f" % V[r][0] for r in POS + NUL]); print("%-14s" % "floor s", *["%8.4f" % s[r] for r in POS + NUL])
for k, x in out["texts"].items(): print("%-14s" % k, *["%8.4f" % x["vals"].get(r, float('nan')) for r in POS + NUL], x["verdict"], x["missed"], x["overshoot"])
