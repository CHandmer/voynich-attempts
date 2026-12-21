"""Registered + amended 2026-12-04 (NOTES): zodiac B-ness vs sign order without -edy. -> reports/zodiac_drift.json"""
import sys, json, math, random, pathlib, numpy as np
from collections import Counter, defaultdict
from scipy.stats import spearmanr
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
Z = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
SIGN = ["Pisces", "Aries d", "Aries l", "Taurus d", "Taurus l", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius"]
ok = lambda w: "?" not in w and "*" not in w and "edy" not in w
c = {"A": Counter(), "B": Counter()}; zt = defaultdict(lambda: {"ring": [], "label": []}); zall = defaultdict(list)
for l in W.parse(R / "data/raw/ZL3b-n.txt"):
    ws = [w for w in l.words if ok(w)]
    if l.props.get("L") in ("A", "B"): c[l.props["L"]].update(ws)
    if l.page in Z: zt[l.page]["label" if l.ltype.startswith("L") else "ring"] += ws
    if l.page in Z: zall[l.page] += [w for w in l.words if "?" not in w and "*" not in w]
nA, nB = sum(c["A"].values()), sum(c["B"].values()); V = set(c["A"]) | set(c["B"]); a = 0.5
lo = lambda w: math.log((c["B"][w] + a) / (nB + a * len(V))) - math.log((c["A"][w] + a) / (nA + a * len(V)))
freq = lambda w: c["A"][w] + c["B"][w] >= 5
def score(ws):
    s = [lo(w) for w in ws if freq(w)]; return (float(np.mean(s)) if s else None), (len(s) / len(ws) if ws else None)
def perm_p(x, n=100000, seed=0):
    rng = np.random.default_rng(seed); x = np.array(x); idx = np.arange(len(x)); obs = spearmanr(idx, x)[0]
    nul = np.array([spearmanr(idx, rng.permutation(x))[0] for _ in range(n)]); return float(obs), float((1 + (nul >= obs).sum()) / (1 + n))
out = dict(pages={})
for kind in ("all", "ring", "label"):
    sc, sh = [], []
    for p in Z:
        ws = zt[p]["ring"] + zt[p]["label"] if kind == "all" else zt[p][kind]; s, f = score(ws); sc.append(s); sh.append(f)
    out[kind] = dict(scores=sc, scored_share=sh, rho_p=perm_p(sc), share_rho_p=perm_p(sh))
f72 = [Z.index(p) for p in ["f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1"]]
out["within_f72"] = perm_p([out["all"]["scores"][i] for i in f72])
mk = {"qok_initial": lambda w: w.startswith("qok"), "dy_not_edy": lambda w: w.endswith("dy") and not w.endswith("edy"),
      "chol_chor_shol_shor": lambda w: w in ("chol", "chor", "shol", "shor"), "daiin": lambda w: w == "daiin"}
out["markers"] = {k: dict(rates=[sum(f(w) for w in zall[p]) / len(zall[p]) for p in Z]) for k, f in mk.items()}
for k in out["markers"]: out["markers"][k]["rho_p"] = perm_p(out["markers"][k]["rates"])
rho, p = out["all"]["rho_p"]
out["verdict"] = "later signs are more B-like on non-edy features" if p < 0.01 else "suggestive" if p < 0.05 else "not confirmed: the -edy rise is not part of a general A-to-B shift"
for i, s in enumerate(SIGN): print(f"{s:12s} score {out['all']['scores'][i]:+.3f} scored {out['all']['scored_share'][i]:.2f}  ring {out['ring']['scores'][i]:+.3f}  label {out['label']['scores'][i] if out['label']['scores'][i] is None else round(out['label']['scores'][i],3)}")
for k in ("all", "ring", "label"): print(k, "rho, p", [round(x, 4) for x in out[k]["rho_p"]], "scored-share rho, p", [round(x, 4) for x in out[k]["share_rho_p"]])
print("within f72", [round(x, 4) for x in out["within_f72"]])
for k, v in out["markers"].items(): print(k, [round(x, 3) for x in v["rates"]], [round(x, 4) for x in v["rho_p"]])
print("VERDICT", out["verdict"])
json.dump(out, open(R / "reports/zodiac_drift.json", "w"), indent=1)
