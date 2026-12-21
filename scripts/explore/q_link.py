"""Registered 2026-12-14 (NOTES): is q a left-conditioned link sign? Matched-pair alternations qo+X/o+X, ch+X/sh+X, o+X/X."""
import sys, json, math, collections, pathlib
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
from gap_starts import parse
from kober import units
from kober_q2 import cmi
R = HERE.parents[1]
def ctx(P, pages):
    out = []
    for p in pages:
        for l in P[p]:
            for i, w in enumerate(l):
                if w == "|": continue
                L = "LINE" if i == 0 else ("GAP" if l[i - 1] == "|" else units(l[i - 1])[-1])
                Rc = "END" if i == len(l) - 1 else ("GAP" if l[i + 1] == "|" else units(l[i + 1])[0])
                out.append((p, w, L, Rc))
    return out
def alt(w, kind):
    if kind == "q": return (1, w[2:]) if w.startswith("qo") else (0, w[1:]) if w.startswith("o") else None
    if kind == "chsh": return (1, w[2:]) if w.startswith("sh") else (0, w[2:]) if w.startswith("ch") else None
    if kind == "o": return (1, w[1:]) if w.startswith("o") else None if w.startswith("q") or not w else (0, w)
def measure(rows, kind, keep, nperm, rng):
    v, x, L, Rc = [], [], [], []
    for p, w, l, r in rows:
        a = alt(w, kind)
        if a and a[1] in keep: v.append(a[0]); x.append(keep[a[1]]); L.append(l); Rc.append(r)
    if len(v) < 50: return None
    v, x = np.array(v), np.array(x); enc = lambda s: np.array([hash(t) % 100003 for t in s]); L, Rc = enc(L), enc(Rc)
    order = np.argsort(x, kind="stable"); groups = np.split(order, np.flatnonzero(np.diff(x[order])) + 1)
    hv = 0.0
    for g in groups:
        m = v[g].mean()
        if 0 < m < 1: hv += len(g) / len(v) * -(m * math.log2(m) + (1 - m) * math.log2(1 - m))
    out = {}
    for name, c in (("L", L), ("R", Rc)):
        obs = cmi(c, v, x); null = []
        for _ in range(nperm):
            vp = v.copy()
            for g in groups: vp[g] = v[rng.permutation(g)]
            null.append(cmi(c, vp, x))
        out[name] = (obs - float(np.mean(null))) / hv
    return dict(n=len(v), H=hv, sL=out["L"], sR=out["R"], A=out["L"] - out["R"])
if __name__ == "__main__":
    P = parse(); pages = sorted(P); rows = ctx(P, pages); kinds = ("q", "chsh", "o"); keep = {}
    for k in kinds:
        c = collections.Counter(alt(w, k) for _, w, _, _ in rows if alt(w, k)); xs = {x for _, x in c}
        keep[k] = {x: i for i, x in enumerate(sorted(x for x in xs if c[(0, x)] >= 3 and c[(1, x)] >= 3))}
    rng = np.random.default_rng(0); res = {"point": {k: measure(rows, k, keep[k], 200, rng) for k in kinds}, "n_strata": {k: len(keep[k]) for k in kinds}}
    print(json.dumps(res["point"]), flush=True)
    byp = collections.defaultdict(list)
    for r in rows: byp[r[0]].append(r)
    B = collections.defaultdict(list)
    for b in range(200):
        sel = rng.choice(pages, len(pages) // 2, replace=False); bro = [r for p in sel for r in byp[p]]   # DEVIATION 2026-12-14: half-samples w/o replacement (with-replacement bootstrap inflates plug-in MI; its CIs excluded the point)
        m = {k: measure(bro, k, keep[k], 20, rng) for k in kinds}
        for k in kinds: B[k].append(m[k]["A"])
        B["q-chsh"].append(m["q"]["A"] - m["chsh"]["A"]); B["q-o"].append(m["q"]["A"] - m["o"]["A"])
        for k in kinds: B["sL_" + k].append(m[k]["sL"]); B["sR_" + k].append(m[k]["sR"])
    pt = {k: res["point"][k]["A"] for k in kinds}; pt["q-chsh"] = pt["q"] - pt["chsh"]; pt["q-o"] = pt["q"] - pt["o"]
    for k in kinds: pt["sL_" + k] = res["point"][k]["sL"]; pt["sR_" + k] = res["point"][k]["sR"]
    res["half_sample_sd"] = {k: round(float(np.std(v)), 4) for k, v in B.items()}
    res["ci95"] = {k: [round(pt[k] - 1.96 * float(np.std(v)), 4), round(pt[k] + 1.96 * float(np.std(v)), 4)] for k, v in B.items()}
    print(json.dumps(res["ci95"]), flush=True); json.dump(res, open(R / "reports/q_link.json", "w"), indent=1, default=float)
