"""Train page-fold CV screen for named-model candidates (registered 2026-12-14, NOTES). Uses TRAIN pages only: 5 folds by page index;
each fold fits on the other 4 and scores the held-out fold. Gain = base bits - candidate bits per word, pooled; 95% CI by page bootstrap.
Usage: glm_cv.py calibrate  |  glm_cv.py screen NAME '+G1,G2' or '-G1,G2' (add to / remove from CP6)."""
import sys, json, pathlib, hashlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
D = R / "data"; P = G.load(); V = sorted(set(G.stream(P["train"])[0] + G.stream(P["val"])[0] + G.stream(P["test"])[0]))
lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM", "PALT", "PALT-cs", "PALT-kt", "XALT-cs", "XALT-kt", "XLF"]: lam[g] = 1e-4
CP6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
K = 5; CACHE = D / "glm_cv_cache"; CACHE.mkdir(exist_ok=True)
def fold_bits(groups):
    """-> list over train pages of (sum bits, n words), each page scored by the fit on the other folds (cached per group set)."""
    tag = "_".join(sorted(groups)); f = CACHE / f"{hashlib.sha1(tag.encode()).hexdigest()[:12]}_{len(groups)}.json"
    if f.exists() and json.load(open(f))["groups"] == sorted(groups): return json.load(open(f))["pages"]
    tr = P["train"]; out = [None] * len(tr)
    for k in range(K):
        Pk = {"train": [p for i, p in enumerate(tr) if i % K != k], "val": [p for i, p in enumerate(tr) if i % K == k]}
        b, e, _, _ = G.run_split(groups, Pk, lam, V); idx = [i for i in range(len(tr)) if i % K == k]
        acc = {}
        for a, n, c, pi in e[2]: s = acc.setdefault(pi, [0.0, 0]); s[0] += float(np.nansum(b[a:a + n])); s[1] += 1
        for j, i in enumerate(idx): out[i] = acc.get(j, [0.0, 0])
    json.dump(dict(groups=sorted(groups), pages=out), open(f, "w")); return out
def gain(base, cand, B=2000, seed=0):
    x = np.array(fold_bits(base)); y = np.array(fold_bits(cand)); assert (x[:, 1] == y[:, 1]).all()
    d = x[:, 0] - y[:, 0]; n = x[:, 1]; g = d.sum() / n.sum(); r = np.random.default_rng(seed); bs = []
    for _ in range(B): i = r.integers(0, len(d), len(d)); bs.append(d[i].sum() / n[i].sum())
    return dict(gain=float(g), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], pages=int(len(d)), words=int(n.sum()))
def variant(spec):
    gs = [g for g in spec[1:].split(",") if g]
    return CP6 + [g for g in gs if g not in CP6] if spec[0] == "+" else [g for g in CP6 if g not in gs]
if __name__ == "__main__":
    out = R / "reports/glm_cv.json"; res = json.load(open(out)) if out.exists() else {}
    if sys.argv[1] == "calibrate":
        # known half-A outcomes: LW +0.110 (gain), PU3 +0.009 (gain), PALT -0.015 (loss), XALT -0.0015 (null, train +0.026), PRUNE3 +0.013 (null, train -0.084)
        cal = {"LW (remove; expect CV gain of keeping > 0)": ("-LW,LWM", -1), "PU3 (remove; expect > 0)": ("-PU3,PUL3", -1),
               "PALT (add; expect <= 0)": ("+PALT", 1), "XALT (add; expect <= 0)": ("+XALT", 1), "PRUNE3 (remove LEN,IDX,XS; expect >= 0)": ("-LEN,IDX,XS", 1)}
        res["calibration"] = {}
        for name, (spec, sign) in cal.items():
            r = gain(CP6, variant(spec))
            if sign < 0: r = dict(r, gain=-r["gain"], ci95=[-r["ci95"][1], -r["ci95"][0]], note="sign flipped: value of KEEPING the set")
            res["calibration"][name] = r; print(name, json.dumps(r), flush=True); json.dump(res, open(out, "w"), indent=1)
    elif sys.argv[1] == "screen":
        r = gain(CP6, variant(sys.argv[3])); res.setdefault("screen", {})[sys.argv[2]] = dict(r, spec=sys.argv[3]); print(sys.argv[2], json.dumps(r)); json.dump(res, open(out, "w"), indent=1)
