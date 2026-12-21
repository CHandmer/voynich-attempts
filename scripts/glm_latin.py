"""Round 5 language control (NOTES 2026-12-02): the GLM (without DIA) against the reference transformer config on Latin
(vms.streams.corpora()['Latin'], 1500-char blocks), on the same characters. Is a named-vs-black-box gap of the VMS's size normal
for a natural language? Pages = runs of 25 lines (Latin has no folios). -> data/out_glm_latin.json
  python -I glm_latin.py glm   (CPU)   |   python -I glm_latin.py tf   (GPU, 1 seed)   |   python -I glm_latin.py compare"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
from vms.streams import corpora
D = R / "data"; C = {k: (v if v.endswith("\n") else v + "\n") for k, v in corpora()["Latin"].items()}   # blocks may end mid-line: close the last line
def pages(s):
    ls = [l.split(" ") for l in s.split("\n")[:-1]]
    return [(f"b{i}", [(ws, j == 0, 2) for j, ws in enumerate(ls[i:i + 25])]) for i in range(0, len(ls), 25)]
P = {k: pages(C[k]) for k in ("train", "val", "test")}
for k in P: assert G.stream(P[k])[0] == C[k], k
if sys.argv[1] == "glm":
    V = sorted(set(C["train"] + C["val"] + C["test"])); lam = json.load(open(D / "out_glm_gate.json"))["lam"]; out = {}
    for name, gs in (("base", ["NG", "IDX"]), ("named", ["NG", "IDX", "XW", "LP", "LEN", "XP", "PC", "RC"])):
        b, e, nf, _ = G.run_split(gs, P, lam, V, ev="test"); np.save(D / f"glm_latin_{name}_test.npy", b); out[name] = G.per_word(b, e[2])[0]; print(name, out[name], nf, flush=True)
    json.dump(out, open(D / "out_glm_latin_glm.json", "w"), indent=1)
elif sys.argv[1] == "tf":
    import context_split as CS; CS.THROTTLE = CS.THROTTLE or 0.03
    r = CS.run(C["train"], C["val"], C["test"], 0, "full", per_char=True); np.save(D / "glm_latin_tf_test.npy", r["per_char"]); print("tf", r["test"], flush=True)
else:
    e = G.stream(P["test"]); tf = np.load(D / "glm_latin_tf_test.npy"); out = {}
    for name in ("base", "named"):
        out[name] = G.compare(np.load(D / f"glm_latin_{name}_test.npy"), tf, e[2]); print(name, {k: out[name][k] for k in ("words", "glm_bpw", "tf_bpw", "gap_bpw", "gap_ci95")})
    json.dump(out, open(D / "out_glm_latin.json", "w"), indent=1)
if sys.argv[1] == "where":   # gap by position in word (advisor 2026-12-02: location discriminates estimator noise from structure)
    from collections import defaultdict
    e = G.stream(P["test"]); b = np.load(D / "glm_latin_named_test.npy"); tf = np.load(D / "glm_latin_tf_test.npy"); ok = ~np.isnan(tf); agg = defaultdict(float)
    for t, r in enumerate(e[1]):
        if ok[t]: agg["sep" if e[0][t] in " \n" else ("onset" if not r[0] else "interior")] += b[t] - tf[t]
    print({k: round(v / len(e[2]), 3) for k, v in agg.items()}, "words", len(e[2]))
