"""2026-12-06 descriptive: W4 residualised on own edge glyphs; W5pp by frequency band and Currier language."""
import sys, random, json, pickle, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts")]
import census as C, yardstick2 as Y
G = C.glyphs
def w4res(mode):
    def f(P):
        ws = [w for p in P for l in p["lines"] for w in l]
        key = {"none": lambda w: 0, "first": lambda w: G(w)[0], "last": lambda w: G(w)[-1], "both": lambda w: (G(w)[0], G(w)[-1])}[mode]
        S = collections.defaultdict(list)
        for w in ws: S[key(w)].append(len(G(w)))
        mu = {k: np.mean(v) for k, v in S.items()}; res = lambda w: len(G(w)) - mu[key(w)]
        var = np.var([res(w) for w in ws]) or 1
        return C.ratio_terms(lambda p: (sum(res(a) * res(b) / var for l in p["lines"] for a, b in zip(l, l[1:])), sum(max(0, len(l) - 1) for l in p["lines"])))(P)
    return f
def w5band(keep):
    def f(P):
        return C.ratio_terms(lambda p: (sum(l[i] == l[j] and keep(l[i]) for l in p["lines"] for i in range(len(l)) for j in range(i + 2, len(l))), sum(max(0, (len(l) - 1) * (len(l) - 2) // 2) for l in p["lines"])))(P)
    return f
D = {}
def run(name, P, cls_, k=20):
    C.set_text_class(cls_); Pi = Y.interior(P); res = {}
    for m in ("none", "first", "last", "both"): res[f"W4 resid {m}"] = Y.summ(w4res(m), "line", Pi)
    rank = {w: i for i, (w, _) in enumerate(collections.Counter(w for p in Pi for l in p["lines"] for w in l).most_common())}
    for bn, kp in (("all", lambda w: True), ("top20", lambda w: rank[w] < 20), ("21-200", lambda w: 20 <= rank[w] < 200), ("rare>200", lambda w: rank[w] >= 200)):
        res[f"W5pp {bn}"] = Y.summ(w5band(kp), "pp", Pi)
    D[name] = res; print(name, {k: v[0] for k, v in res.items()}, flush=True)
V = C.vms_pages("ZL")
run("VMS", V, "VMS"); run("VMS A", [p for p in V if p["meta"]["lang"] == "A"], "VMS"); run("VMS B", [p for p in V if p["meta"]["lang"] == "B"], "VMS")
run("Takahashi", C.vms_pages("T"), "Takahashi")
rng = random.Random(7); run("VMS negctrl", [C.cp(p, [(l[:1] + rng.sample(l[1:-1], len(l) - 2) + l[-1:]) if len(l) >= 4 else list(l) for l in p["lines"]]) for p in V], "VMS")
T = pickle.load(open(C.CACHE, "rb"))
for nm in ("Grille:301", "GrilleS:301", "DEdge:301", "DMark:301", "Timm:303"): run(nm, T[nm], nm)
json.dump(D, open(R / "reports/w4_w5_decompose.json", "w"), indent=1)
