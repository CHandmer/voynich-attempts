"""Registered 2026-12-03 (NOTES): conditional MI checks for W6 (prefix-length agreement) vs the junction, VMS ZL, within-line null."""
import sys, json, random, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, core_syllable as CS
V = C.vms_pages(); C.set_text_class("VMS")
def pc(w): p = CS.dec(w)[0]; return min(len(C.glyphs(p)) if p else 0, 2)
def make(key):
    def f(P): return C.pmi_terms(P, lambda p: [key(a, b) for l in p["lines"] for a, b in zip(l, l[1:])])
    return f
S = {
 "U1": make(lambda a, b: (pc(a), pc(b))),
 "P1L1_P2": make(lambda a, b: ((pc(a), C.glyphs(a)[-1]), pc(b))),
 "L1_P2": make(lambda a, b: (C.glyphs(a)[-1], pc(b))),
 "U2": make(lambda a, b: (C.glyphs(a)[-1], C.glyphs(b)[0])),
 "L1P1P2_F2": make(lambda a, b: ((C.glyphs(a)[-1], pc(a), pc(b)), C.glyphs(b)[0])),
 "P1P2_F2": make(lambda a, b: ((pc(a), pc(b)), C.glyphs(b)[0])),
}
rng = random.Random(7); K = C.K; nulls = [C.n_line(V, rng) for _ in range(K)]
T = {k: np.hstack([f(V), np.mean([f(Q) for Q in nulls], axis=0)]) for k, f in S.items()}
def comb(T, idx):
    e = {k: C.est(T[k][idx]) for k in T}
    return dict(U1=e["U1"], C1=e["P1L1_P2"] - e["L1_P2"], U2=e["U2"], C2=e["L1P1P2_F2"] - e["P1P2_F2"])
n = len(V); obs = comb(T, np.arange(n)); r2 = np.random.default_rng(0); bs = [comb(T, r2.integers(0, n, n)) for _ in range(1000)]
out = {}
for k in obs:
    xs = np.array([b[k] for b in bs]); out[k] = dict(E=float(obs[k]), se=float(xs.std(ddof=1)), z=float(obs[k] / xs.std(ddof=1)))
out["C1_over_U1"] = obs["C1"] / obs["U1"]; out["C2_over_U2"] = obs["C2"] / obs["U2"]
print(json.dumps(out, indent=1)); json.dump(out, open(R / "reports/w6_cond.json", "w"), indent=1)
