"""Pre-registered 2026-11-21 (NOTES): G11 = G9 + page vocabulary correlated along spelling families (1-edit graph smoothing).
Fit (alpha, beta) on TRAIN pages (E(1) and S11), score once on HELD-OUT pages. -> data/out_g11.json"""
import sys, json, math, pathlib, random
import numpy as np, scipy.sparse as sp
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import g9_model as G9, shootout as SH, shuffle_c_variants as SV, colocality as CL
from minimal_model import slot
from vms.battery import battery, NAMES
V, P = G9.V, G9.P
D = cdist(V, V, scorer=Levenshtein.distance, score_cutoff=1, workers=16, dtype=np.int8)
ri, ci = np.where(D == 1); A = sp.csr_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(V), len(V)))
deg = np.asarray(A.sum(1)).ravel(); Ahat = sp.diags(1 / np.maximum(deg, 1)) @ A; has = deg > 0
print(f"train vocabulary {len(V)} types, {len(ri) // 2} one-edit links, {has.mean():.2f} with a neighbour", flush=True)
def smooth(m, beta):
    if beta == 0: return m
    s = Ahat @ m; return np.where(has, (1 - beta) * m + beta * s, m)
def gen(seed, alpha, beta):
    rng = random.Random(seed); nr = np.random.default_rng(seed); out = []
    for f, ls in SV.pages.items():
        m1 = smooth(nr.gamma(alpha * P) / (alpha * P), beta); m2 = smooth(nr.gamma(alpha * P) / (alpha * P), beta)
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
def e1(pages_by_lab, nnull):
    r = {lab: CL.analyse(CL.enc_pages(pg), f"   {lab}", nnull=nnull) for lab, pg in pages_by_lab.items()}
    return r
def split(corp, want):
    by = {"A": [], "B": []}
    for f, spl, ls in corp:
        if (spl == "train") == (want == "train") and SH.LANG.get(f) in by: by[SH.LANG[f]].append([w for l in ls for w in l])
    return by
if __name__ == "__main__" and "g11_model" in sys.argv[0]:
    real = [(f, SV.sp(f), [l for l, _ in ls]) for f, ls in SV.pages.items()]
    print("real train:"); rt = e1(split(real, "train"), 20); E1t = np.mean([rt[k]["E"]["1"] for k in rt])
    S11t = battery({f: ls for f, spl, ls in real if spl == "train"})["S11_local_repeat"]; print(f"targets (train): E(1) {E1t:.4f}, S11 {S11t:.3f}", flush=True)
    OUT = {"train_target": dict(E1=E1t, S11=S11t), "grid": {}}
    for alpha in (300, 100, 30):
        for beta in (0, 0.5, 0.8, 0.95):
            corp = gen(0, alpha, beta); g = e1(split(corp, "train"), 20); E1 = np.mean([g[k]["E"]["1"] for k in g])
            S11 = battery({f: ls for f, spl, ls in corp if spl == "train"})["S11_local_repeat"]; obj = abs(E1 - E1t) / 0.01 + abs(S11 - S11t) / 0.3
            OUT["grid"][f"{alpha},{beta}"] = dict(E1=E1, S11=S11, obj=obj)
            print(f"alpha {alpha:3d} beta {beta:.2f}: train E(1) {E1:.4f}  S11 {S11:.3f}  objective {obj:.2f}", flush=True)
            json.dump(OUT, open(R / "data/out_g11.json", "w"), indent=1)
    best = min(OUT["grid"], key=lambda k: OUT["grid"][k]["obj"]); alpha, beta = float(best.split(",")[0]), float(best.split(",")[1]); OUT["chosen"] = best
    print("chosen", best, flush=True)
    # held-out scoring, once
    sh = json.load(open(R / "data/out_shootout.json")); ref, se, Aref, Bref = sh["reference"], sh["ref_se"], sh["A"], sh["B"]
    runs, colo = [], []
    for s in range(3):
        corp = gen(s, alpha, beta); runs.append(battery({f: ls for f, spl, ls in corp if spl != "train"}, seed=s))
        if s == 0: colo = e1(split(corp, "held"), 50)
    mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
    tol = {n: max(2 * math.sqrt(se[n] ** 2 + sd[n] ** 2), abs(Aref[n] - Bref[n]) / 2) for n in NAMES}; ok = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
    print("real held-out:"); rh = e1(split(real, "held"), 50)
    OUT["held"] = dict(battery=mean, sd=sd, tol=tol, passed=ok, score=sum(ok.values()), coloc=colo, coloc_real=rh)
    print(f"HELD-OUT battery {sum(ok.values())}/12; fails: {[n for n in NAMES if not ok[n]]}")
    for n in NAMES: print(f"  {n:20s} G11 {mean[n]:8.3f}  VMS {ref[n]:8.3f}  tol {tol[n]:.3f} {'' if ok[n] else 'FAIL'}")
    for lab in ("A", "B"): print(f"  held-out {lab}: E(1) G11 {colo[lab]['E']['1']:.4f} vs real {rh[lab]['E']['1']:.4f}; z(>=3) G11 {colo[lab]['z']['>=3']:.1f} vs real {rh[lab]['z']['>=3']:.1f}")
    fit = all(abs(colo[l]["E"]["1"] - rh[l]["E"]["1"]) <= 0.02 and colo[l]["z"][">=3"] < -3 for l in ("A", "B"))
    OUT["verdict"] = "fits battery and page clustering" if sum(ok.values()) >= 9 and fit else "does not fit"; print("VERDICT:", OUT["verdict"])
    json.dump(OUT, open(R / "data/out_g11.json", "w"), indent=1)
