"""Joint-test progress metric (2026-12-04): per generator, RMS over W1-W9b of (median gen E - VMS E)/VMS SE, plus rows consistent and W9 z.
Lower RMS = closer to the VMS's neighbour structure. Pooled classes (Timm, Verse, ...) pool several texts; read their 'cons' with care."""
import sys, json, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]
RES = json.load(open(R / "data/out_census.json"))["cells"]; VM = RES["VMS"]
rows = ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W9b"]
def line(n, E):
    z = {r: (np.median(E[r]) - VM[r]["E"]) / VM[r]["se"] for r in rows}; rms = float(np.sqrt(np.mean([v * v for v in z.values()])))
    ok = sum(min(E[r]) - 2 * VM[r]["se"] <= VM[r]["E"] <= max(E[r]) + 2 * VM[r]["se"] for r in rows)
    nt = ["W1", "W4", "W7", "W9", "W9b"]; rms_nt = float(np.sqrt(np.mean([z[r] ** 2 for r in nt])))   # rows no version was tuned on
    print(f"{n:9s} cons {ok:2d}/10  RMS z {rms:6.1f}  never-tuned RMS {rms_nt:5.1f}  " + " ".join(f"{r}:{z[r]:+.1f}" for r in rows)); return dict(rms=rms, rms_never_tuned=rms_nt, cons=int(ok), z=z)
out = {}
cl = collections.defaultdict(lambda: collections.defaultdict(list))
for k, v in RES.items():
    if ":" in k and all(r in v for r in rows):
        for r in rows: cl[k.split(":")[0]][r].append(v[r]["E"])
for c in ("D0", "DMark", "Timm", "GrilleS", "Verse", "Bible"):
    if c in cl: out[c] = line(c, cl[c])
for f, n in (("census_joint.json", "v1"), ("census_joint2.json", "v2"), ("census_joint3.json", "v3"), ("census_joint4.json", "v4"), ("census_joint5.json", "v5")):
    p = R / "reports" / f
    if p.exists(): d = json.load(open(p)); d = d.get("B", d.get("B2", d)); out[n] = line(n, d["E"])
p6 = R / "reports/census_joint6.json"
if p6.exists():
    d = json.load(open(p6)); out["timmK1"] = line("timmK1", d["timm_k1"]["E"]); out["v6"] = line("v6", d["dhab6"]["E"])
json.dump(out, open(R / "reports/joint_progress.json", "w"), indent=1)
