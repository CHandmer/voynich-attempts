"""Post-hoc checks (advisor) on the A -ol <-> B -edy correspondence: (1) marginal-removed profiles + CSLS-MNN; (2) log-linear stem x ending x type,
no-three-way model; (3) full ending distribution per stem; (4) robustness over CSLS k and affix-list size. -> data/out_rosetta_affix_checks.json"""
import sys, zlib, json
import numpy as np
from collections import Counter
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import rosetta_affix as RF, minimal_order_types as MT
import statsmodels.api as sm
OWN = RF.OWN; T, _ = MT.page_types(OWN); h = lambda k: zlib.crc32(k.encode())
Ak = sorted([k for k in OWN if T[k] == 0], key=h); Bk = sorted([k for k in OWN if T[k] == 1], key=h); out = {}
def csls(m, k):
    return 2 * m - np.sort(m, 1)[:, -k:].mean(1)[:, None] - np.sort(m, 0)[-k:, :].mean(0)[None, :]
def mnn(m, aff, k):
    c = csls(m, k); f = c.argmax(1); b = c.argmax(0); return [(aff[i], aff[f[i]]) for i in range(len(aff)) if b[f[i]] == i]
def Mres(c1, c2, aff):
    """marginal-removed: log((n+0.5) / expected) with expected = stem total x ending total / N, per side; cosine over shared stems"""
    def tab(c):
        p = RF.profiles(c, aff, "suf"); return p
    p1, p2 = tab(c1), tab(c2); stems = sorted(s for s in set().union(*p1.values()) & set().union(*p2.values()))
    def mat(p):
        X = np.array([[p[x][s] for s in stems] for x in aff], float); N = X.sum(); E = X.sum(1, keepdims=True) * X.sum(0, keepdims=True) / N
        L = np.log((X + 0.5) / (E + 0.5)); L -= L.mean(1, keepdims=True); return L / (np.linalg.norm(L, axis=1, keepdims=True) + 1e-12)
    return mat(p1) @ mat(p2).T
rng = np.random.default_rng(3); nA = sum(RF.words(Ak).values())
def avgM(fn, sa, sb, aff, reps=10):
    return np.mean([fn(RF.words(sa), RF.words(RF.take(sb, sum(RF.words(sa).values()), rng)), aff) for _ in range(reps)], 0)
call = RF.words(list(OWN)); nid = lambda P: sorted(p for p in P if p[0] != p[1])
# (1) + (4)
rob = {}
for n in (20, 25, 30):
    aff = RF.affixes(call, "suf", n, 4)
    for nm, fn in (("raw", lambda a, b, af: RF.M(a, b, af, "suf")), ("resid", Mres)):
        mf, m1, m2 = avgM(fn, Ak, Bk, aff), avgM(fn, Ak[0::2], Bk[0::2], aff), avgM(fn, Ak[1::2], Bk[1::2], aff)
        wa, wb = fn(RF.words(Ak[0::2]), RF.words(Ak[1::2]), aff), fn(RF.words(Bk[0::2]), RF.words(Bk[1::2]), aff)
        for k in (1, 3, 5):
            r = dict(full=nid(mnn(mf, aff, k)), rep=sorted(set(nid(mnn(m1, aff, k))) & set(nid(mnn(m2, aff, k)))),
                     withinA=[len(mnn(wa, aff, k)), len(nid(mnn(wa, aff, k)))], withinB=[len(mnn(wb, aff, k)), len(nid(mnn(wb, aff, k)))])
            rob[f"n{n} {nm} k{k}"] = r; print(f"n{n} {nm:5s} k{k}: within A mnn/non-id {r['withinA']} B {r['withinB']} | AB non-id {r['full']} | replicating {r['rep']}", flush=True)
out["robustness"] = {k: {kk: [list(x) for x in vv] if isinstance(vv, list) and vv and isinstance(vv[0], tuple) else vv for kk, vv in v.items()} for k, v in rob.items()}
# (3) full ending distribution per stem; (2) log-linear
stems = ["ch", "sh", "qok", "ok", "ot", "qot", "k", "d", "cth", "s"]; ends = ["ol", "or", "y", "ey", "eey", "edy", "eedy", "dy", "ar", "al", "aiin", "ain"]
cA, cB = RF.words(Ak), RF.words(Bk); tbl = {}
print("\nper-stem ending shares (A | B); word = stem+ending")
for s in stems:
    a = np.array([cA[s + e] for e in ends], float); b = np.array([cB[s + e] for e in ends], float); tbl[s] = dict(A=a.tolist(), B=b.tolist())
    print(f"{s:4s} A n={int(a.sum()):4d} " + " ".join(f"{e}:{x:.2f}" for e, x in zip(ends, a / max(a.sum(), 1)) if x >= 0.05) +
          f"\n     B n={int(b.sum()):4d} " + " ".join(f"{e}:{x:.2f}" for e, x in zip(ends, b / max(b.sum(), 1)) if x >= 0.05))
out["table"] = dict(stems=stems, ends=ends, counts=tbl)
rows = [(s, e, t, tbl[s][t][j]) for s in stems for j, e in enumerate(ends) for t in ("A", "B")]
import pandas as pd
df = pd.DataFrame(rows, columns=["stem", "end", "type", "n"])
import statsmodels.formula.api as smf
f2 = smf.glm("n ~ C(stem)*C(type) + C(end)*C(type) + C(stem)*C(end)", df, family=sm.families.Poisson()).fit()
f1 = smf.glm("n ~ C(stem)*C(type) + C(end)*C(type)", df, family=sm.families.Poisson()).fit()
out["loglinear"] = dict(dev_no3way=f2.deviance, df_no3way=f2.df_resid, dev_no_stem_end=f1.deviance, df_no_stem_end=f1.df_resid, total_dev_null=f2.null_deviance)
print(f"\nlog-linear: null dev {f2.null_deviance:.0f}; [stem*type + end*type + stem*end] residual dev {f2.deviance:.0f} on {f2.df_resid} df "
      f"(the 3-way stem x end x type interaction left)")
df["fit"] = f2.fittedvalues; df["pr"] = (df.n - df.fit) / np.sqrt(df.fit)
print("largest 3-way residuals (Pearson):"); print(df.reindex(df.pr.abs().sort_values(ascending=False).index).head(14).to_string(index=False))
out["top_resid"] = df.reindex(df.pr.abs().sort_values(ascending=False).index).head(20).to_dict("records")
json.dump(out, open("data/out_rosetta_affix_checks.json", "w"), indent=1, default=float)
