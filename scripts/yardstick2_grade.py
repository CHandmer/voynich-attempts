"""Grade yardstick2 per the 2026-12-06 registration. -> reports/yardstick2.json"""
import json, pathlib, collections, statistics as S
R = pathlib.Path(__file__).resolve().parents[1]; D = json.load(open(R / "reports/yardstick2_raw.json"))
POS = ["W3", "W4", "W6", "W8", "W5pp"]; NUL = ["W1", "W2", "W7", "W9", "W9b"]; FIT = {"DMark": {"W3", "W6", "W8"}, "DEdge": {"W3"}}
V, T = D["VMS"], D["Takahashi"]
gate = {}
for r in POS + NUL:
    neg = D["VMS negctrl-pp" if r == "W5pp" else "VMS negctrl-line"][r]
    pos = any(v.get(r) and v[r][2] > 3 for k, v in D.items() if not k.startswith("VMS"))
    ok = abs(neg[2]) < 2 and (pos or r in NUL)
    if r == "W5pp": ok = ok and abs(V[r][0] - 0.0038) <= 0.0010
    gate[r] = dict(neg_z=neg[2], pos_ctrl=pos, admitted=ok)
s = {r: max(V[r][1], abs(V[r][0] - T[r][0])) for r in POS + NUL}
res = {}
for k, v in D.items():
    if k.startswith("VMS") or k == "Takahashi": continue
    g = k.split(":")[0]; fit = FIT.get(g, set())
    rows = [r for r in POS if gate[r]["admitted"] and r in v and r not in fit]
    m = {r: abs(v[r][0] - V[r][0]) <= 2 * s[r] for r in rows}
    over = [r for r in NUL if r in v and v[r][0] > V[r][0] + 2 * s[r]]
    nm = sum(m.values())
    verdict = "MATCH" if (len(rows) >= 3 and nm == len(rows) and not over) else "PARTIAL" if rows and nm >= len(rows) / 2 else "MISS"
    res[k] = dict(verdict=verdict, matched=[r for r in rows if m[r]], missed=[r for r in rows if not m[r]], null_overshoot=over, z={r: round((v[r][0] - V[r][0]) / s[r], 1) for r in POS + NUL if r in v})
fam = collections.defaultdict(collections.Counter)
for k, x in res.items(): fam[k.split(":")[0] if not k.startswith("cipher") else "cipher"][x["verdict"]] += 1
out = dict(gate=gate, floor=s, vms={r: V[r] for r in POS + NUL}, tak={r: T[r] for r in POS + NUL}, texts=res, families={k: dict(v) for k, v in fam.items()})
json.dump(out, open(R / "reports/yardstick2.json", "w"), indent=1)
print("GATES", {r: (g["neg_z"], g["admitted"]) for r, g in gate.items()})
print("FLOOR", {r: round(x, 4) for r, x in s.items()})
print("VMS", {r: V[r][0] for r in POS})
for f, c in out["families"].items(): print(f, c)
for k, x in res.items():
    if x["verdict"] != "MISS": print(k, x["verdict"], x["matched"], x["missed"], x["null_overshoot"])
