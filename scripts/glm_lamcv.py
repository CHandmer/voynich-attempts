"""Round 24 (registered 2026-12-14, NOTES): choose CP6's L2 strengths by train page-fold CV (no val reads), then score once on val half A.
Search: global scale, then per-family scales (coordinate descent, one pass), factors 1/3 and 3; a change is kept if CV gain >= 0.002."""
import sys, json, hashlib, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G, glm_cv as C
FAM = {"inside": ["NG", "IDX"], "prevword": ["XW", "XW1", "XW2", "XW3", "XP", "XWD", "XG", "XWA", "XS", "XSM", "LENP"],
       "line": ["LP", "LEN", "LEN2", "LW", "LWM"], "dialect": ["DIA", "DIA2"]}
lam0 = dict(C.lam); keys_all = sorted({g for f in FAM.values() for g in f})
for g in keys_all: lam0.setdefault(g, lam0["*"])
def fold_bits(lam):
    tag = json.dumps(sorted(lam.items())); f = C.CACHE / f"lam_{hashlib.sha1(tag.encode()).hexdigest()[:12]}.json"
    if f.exists(): return json.load(open(f))["pages"]
    tr = C.P["train"]; out = [None] * len(tr)
    for k in range(C.K):
        Pk = {"train": [p for i, p in enumerate(tr) if i % C.K != k], "val": [p for i, p in enumerate(tr) if i % C.K == k]}
        b, e, _, _ = G.run_split(C.CP6, Pk, lam, C.V); idx = [i for i in range(len(tr)) if i % C.K == k]; acc = {}
        for a, n, c, pi in e[2]: s = acc.setdefault(pi, [0.0, 0]); s[0] += float(np.nansum(b[a:a + n])); s[1] += 1
        for j, i in enumerate(idx): out[i] = acc.get(j, [0.0, 0])
    json.dump(dict(lam=lam, pages=out), open(f, "w")); return out
def cvg(base, cand):
    x, y = np.array(fold_bits(base)), np.array(fold_bits(cand)); return float((x[:, 0] - y[:, 0]).sum() / x[:, 1].sum())
def scaled(lam, gs, s): return {k: (v * s if k in gs else v) for k, v in lam.items()}
out = R / "reports/glm_round24.json"; log = []
cur = dict(lam0)
for step, gs in [("global", keys_all)] + [(f, g) for f, g in FAM.items()]:
    best = (0.002, None)
    for s in (1 / 3, 3):
        g = cvg(cur, scaled(cur, gs, s)); log.append(dict(step=step, scale=s, cv_gain=g)); print(step, s, round(g, 4), flush=True)
        if g > best[0]: best = (g, s)
    if best[1]: cur = scaled(cur, gs, best[1]); log.append(dict(step=step, kept=best[1]))
    json.dump(dict(log=log, lam=cur), open(out, "w"), indent=1)
res = dict(log=log, lam=cur, cv_gain_total=cvg(lam0, cur))
if cur != lam0:
    P = G.load(); e = G.stream(P["val"]); spA = [s for s in e[2] if s[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    b0 = np.load(C.D / "glm_cp6_val_bits.npy"); b, _, nf, _ = G.run_split(C.CP6, P, cur, C.V); np.save(C.D / "glm_r24_LAMCV_val_bits.npy", b)
    res.update(halfA_gain=G.per_word(b0, spA)[0] - G.per_word(b, spA)[0], ci95=G.boot_diff(b, b0, spAX, "X"))
    res["banked"] = "LAMCV" if res["ci95"][0] > 0 else None
else: res["banked"] = None; res["note"] = "no change passed the CV threshold; half A not read"
print(json.dumps({k: v for k, v in res.items() if k != "log"})); json.dump(res, open(out, "w"), indent=1)
