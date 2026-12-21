"""Pre-registered 2026-11-21 (NOTES): G13 = G12 with spelling families over 1 AND 2 edits (page-multiplier smoothing over
the 2-edit graph too), objective adds E(2) and Zipf. -> data/out_g13.json"""
import sys, json, math, pathlib, random
import numpy as np, scipy.sparse as sp
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import g11_model as G11, g12_model as G12, g9_model as G9, shootout as SH, shuffle_c_variants as SV
from minimal_model import slot
from vms.battery import battery, NAMES
V, P = G9.V, G9.P
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
D2 = cdist(V, V, scorer=Levenshtein.distance, score_cutoff=2, workers=16, dtype=np.int8)
ri, ci = np.where(D2 == 2); A2 = sp.csr_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(V), len(V)))
deg2 = np.asarray(A2.sum(1)).ravel(); A2hat = sp.diags(1 / np.maximum(deg2, 1)) @ A2; has2 = deg2 > 0
print(f"2-edit links {len(ri) // 2}, share of types with a 2-edit neighbour {has2.mean():.2f}", flush=True)
def smooth2(m, beta, lam):
    s1 = np.where(G11.has, G11.Ahat @ m, m); s2 = np.where(has2, A2hat @ m, m)
    return (1 - beta) * m + beta * ((1 - lam) * s1 + lam * s2)
def gen_base(seed, alpha, beta, lam):
    rng = random.Random(seed); nr = np.random.default_rng(seed); out = []
    for f, ls in SV.pages.items():
        m1 = smooth2(nr.gamma(alpha * P) / (alpha * P), beta, lam); m2 = smooth2(nr.gamma(alpha * P) / (alpha * P), beta, lam)
        nl = []
        for li, (l, ps) in enumerate(ls):
            t = li / max(1, len(ls) - 1); mult = (1 - t) * m1 + t * m2; n = len(l); line = []
            for i in range(n):
                sl = (ps, slot(i, n))
                if sl not in G9.CSA: sl = (False, slot(i, n))
                a = G9.CA.get((sl, line[-1][-1])) if i else None
                idx, w = a if a is not None else G9.CSA[sl]
                w = w * mult[idx]; w = w / w.sum(); line.append(V[idx[int(np.searchsorted(np.cumsum(w), rng.random()))]])
            nl.append(line)
        out.append((f, SV.sp(f), nl))
    return out
def gen(seed, alpha, beta, lam, v, nu=0.6):
    rng = random.Random(seed + 1000); out = []
    for f, spl, ls in gen_base(seed, alpha, beta, lam):
        out.append((f, spl, [[G12.variant(w, nu, rng) if rng.random() < v else w for w in l] for l in ls]))
    return out
E2 = lambda r: float(np.mean([r[k]["E"]["2"] for k in r])); E1 = lambda r: float(np.mean([r[k]["E"]["1"] for k in r]))
if __name__ == "__main__":
    real = [(f, SV.sp(f), [l for l, _ in ls]) for f, ls in SV.pages.items()]
    bt = battery({f: ls for f, spl, ls in real if spl == "train"}); rt = G11.e1(G11.split(real, "train"), 20)
    T = dict(E1=E1(rt), E2=E2(rt), S11=bt["S11_local_repeat"], hapax=bt["S3_hapax"], zipf=bt["S2_zipf"]); print("train targets", T, flush=True)
    OUT = {"targets": T, "grid": {}, "model_size": dict(vocab=len(V), slot_table_entries=int(sum(len(i) for i, _ in G9.CSA.values())),
           context_table_entries=int(sum(len(i) for i, _ in G9.CA.values())), train_tokens=int(sum(len(l) for f, s, ls in real if s == "train" for l in ls)))}
    for alpha in (100, 30):
        for beta in (0.8, 0.95):
            for lam in (0.3, 0.6):
                for v in (0.2, 0.3):
                    corp = gen(0, alpha, beta, lam, v); g = G11.e1(G11.split(corp, "train"), 20)
                    b = battery({f: ls for f, spl, ls in corp if spl == "train"})
                    obj = (abs(E1(g) - T["E1"]) / 0.01 + abs(E2(g) - T["E2"]) / 0.01 + abs(b["S11_local_repeat"] - T["S11"]) / 0.3
                           + abs(b["S3_hapax"] - T["hapax"]) / 0.03 + abs(b["S2_zipf"] - T["zipf"]) / 0.05)
                    OUT["grid"][f"{alpha},{beta},{lam},{v}"] = dict(E1=E1(g), E2=E2(g), S11=b["S11_local_repeat"], hapax=b["S3_hapax"], zipf=b["S2_zipf"], obj=obj)
                    print(f"a {alpha:3d} b {beta:.2f} lam {lam:.1f} v {v:.1f}: E(1) {E1(g):.4f} E(2) {E2(g):.4f} S11 {b['S11_local_repeat']:.2f} hapax {b['S3_hapax']:.3f} zipf {b['S2_zipf']:.3f} obj {obj:.2f}", flush=True)
                    json.dump(OUT, open(R / "data/out_g13.json", "w"), indent=1)
    best = min(OUT["grid"], key=lambda k: OUT["grid"][k]["obj"]); a_, b_, l_, v_ = map(float, best.split(",")); OUT["chosen"] = best; print("chosen", best, flush=True)
    sh = json.load(open(R / "data/out_shootout.json")); ref, se, Aref, Bref = sh["reference"], sh["ref_se"], sh["A"], sh["B"]
    runs = [battery({f: ls for f, spl, ls in gen(s, a_, b_, l_, v_) if spl != "train"}, seed=s) for s in range(3)]
    mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
    tol = {n: max(2 * math.sqrt(se[n] ** 2 + sd[n] ** 2), abs(Aref[n] - Bref[n]) / 2) for n in NAMES}; ok = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
    OUT["held"] = dict(battery=mean, sd=sd, tol=tol, passed=ok, score=sum(ok.values()))
    print(f"HELD-OUT battery {sum(ok.values())}/12; fails: {[n for n in NAMES if not ok[n]]}")
    for n in NAMES: print(f"  {n:20s} G13 {mean[n]:8.3f}  VMS {ref[n]:8.3f}  tol {tol[n]:.3f} {'' if ok[n] else 'FAIL'}")
    corp = gen(7, a_, b_, l_, v_); allp = {"A": [], "B": []}; realp = {"A": [], "B": []}
    for f, spl, ls in corp:
        if SH.LANG.get(f) in allp: allp[SH.LANG[f]].append([w for l in ls for w in l])
    for f, spl, ls in real:
        if SH.LANG.get(f) in realp: realp[SH.LANG[f]].append([w for l in ls for w in l])
    print("all pages (descriptive):"); OUT["coloc_all"] = G11.e1(allp, 50); OUT["coloc_real_all"] = G11.e1(realp, 50)
    sc = sum(ok.values()); OUT["verdict"] = "reproduces (>= 11/12)" if sc >= 11 else "close (9-10/12)" if sc >= 9 else "fails"; print("VERDICT:", OUT["verdict"])
    json.dump(OUT, open(R / "data/out_g13.json", "w"), indent=1)
