"""Pre-registered 2026-11-21 (NOTES): G12 = G11 + per-token variant step (existing neighbour or novel spelling-legal one-unit edit). -> data/out_g12.json"""
import sys, json, math, pathlib, random
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import g11_model as G11, g9_model as G9, shootout as SH, shuffle_c_variants as SV
from zodiac_variants import units, ALPH
from minimal_model import slot
from vms.battery import battery, NAMES
V, P = G9.V, G9.P
TRI = set()
for w in V:
    s = "^^" + w + "$"
    for i in range(len(s) - 2): TRI.add(s[i:i + 3])
legal = lambda w: all(("^^" + w + "$")[i:i + 3] in TRI for i in range(len(w) + 1))
NB = [np.where(G11.D[i] == 1)[0] for i in range(len(V))]; VI = {w: i for i, w in enumerate(V)}
def variant(w, nu, rng):
    if rng.random() < nu:
        u = list(units(w))
        for _ in range(20):
            x = list(u); r = rng.random(); j = rng.randrange(len(x) + (1 if r < 0.2 else 0))
            if r < 0.2: x.insert(j, rng.choice(ALPH))
            elif r < 0.35 and len(x) > 2: del x[j]
            else: x[min(j, len(x) - 1)] = rng.choice(ALPH)
            n = "".join(x)
            if n != w and legal(n): return n
    nb = NB[VI[w]] if w in VI else []
    if len(nb) == 0: return w
    p = P[nb] / P[nb].sum(); return V[nb[int(np.searchsorted(np.cumsum(p), rng.random()))]]
def gen(seed, alpha, beta, v, nu):
    rng = random.Random(seed + 1000); corp = G11.gen(seed, alpha, beta); out = []
    for f, spl, ls in corp:
        out.append((f, spl, [[variant(w, nu, rng) if rng.random() < v else w for w in l] for l in ls]))
    return out
if __name__ == "__main__":
    real = [(f, SV.sp(f), [l for l, _ in ls]) for f, ls in SV.pages.items()]
    bt = battery({f: ls for f, spl, ls in real if spl == "train"}); rt = G11.e1(G11.split(real, "train"), 20)
    T = dict(E1=float(np.mean([rt[k]["E"]["1"] for k in rt])), S11=bt["S11_local_repeat"], hapax=bt["S3_hapax"]); print("train targets", T, flush=True)
    OUT = {"targets": T, "grid": {}}
    for alpha in (100, 30):
        for beta in (0.8, 0.95):
            for v in (0.1, 0.2, 0.3):
                for nu in (0.3, 0.6):
                    corp = gen(0, alpha, beta, v, nu); g = G11.e1(G11.split(corp, "train"), 20); E1 = float(np.mean([g[k]["E"]["1"] for k in g]))
                    b = battery({f: ls for f, spl, ls in corp if spl == "train"}); obj = abs(E1 - T["E1"]) / 0.01 + abs(b["S11_local_repeat"] - T["S11"]) / 0.3 + abs(b["S3_hapax"] - T["hapax"]) / 0.03
                    OUT["grid"][f"{alpha},{beta},{v},{nu}"] = dict(E1=E1, S11=b["S11_local_repeat"], hapax=b["S3_hapax"], h2=b["S1_h2"], zipf=b["S2_zipf"], obj=obj)
                    print(f"a {alpha:3d} b {beta:.2f} v {v:.1f} nu {nu:.1f}: E(1) {E1:.4f} S11 {b['S11_local_repeat']:.2f} hapax {b['S3_hapax']:.3f} zipf {b['S2_zipf']:.3f} h2 {b['S1_h2']:.3f} obj {obj:.2f}", flush=True)
                    json.dump(OUT, open(R / "data/out_g12.json", "w"), indent=1)
    best = min(OUT["grid"], key=lambda k: OUT["grid"][k]["obj"]); a_, b_, v_, n_ = map(float, best.split(",")); OUT["chosen"] = best; print("chosen", best, flush=True)
    sh = json.load(open(R / "data/out_shootout.json")); ref, se, Aref, Bref = sh["reference"], sh["ref_se"], sh["A"], sh["B"]
    runs = [battery({f: ls for f, spl, ls in gen(s, a_, b_, v_, n_) if spl != "train"}, seed=s) for s in range(3)]
    mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
    tol = {n: max(2 * math.sqrt(se[n] ** 2 + sd[n] ** 2), abs(Aref[n] - Bref[n]) / 2) for n in NAMES}; ok = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
    OUT["held"] = dict(battery=mean, sd=sd, tol=tol, passed=ok, score=sum(ok.values()))
    print(f"HELD-OUT battery {sum(ok.values())}/12; fails: {[n for n in NAMES if not ok[n]]}")
    for n in NAMES: print(f"  {n:20s} G12 {mean[n]:8.3f}  VMS {ref[n]:8.3f}  tol {tol[n]:.3f} {'' if ok[n] else 'FAIL'}")
    corp = gen(7, a_, b_, v_, n_); allp = {"A": [], "B": []}; realp = {"A": [], "B": []}
    for f, spl, ls in corp:
        if SH.LANG.get(f) in allp: allp[SH.LANG[f]].append([w for l in ls for w in l])
    for f, spl, ls in real:
        if SH.LANG.get(f) in realp: realp[SH.LANG[f]].append([w for l in ls for w in l])
    print("all pages (descriptive):"); OUT["coloc_all"] = G11.e1(allp, 50); OUT["coloc_real_all"] = G11.e1(realp, 50)
    sc = sum(ok.values()); OUT["verdict"] = "reproduces (>= 11/12)" if sc >= 11 else "close (9-10/12)" if sc >= 9 else "fails"; print("VERDICT:", OUT["verdict"])
    json.dump(OUT, open(R / "data/out_g12.json", "w"), indent=1)
