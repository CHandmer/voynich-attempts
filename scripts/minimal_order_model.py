"""Pre-registered (NOTES.md): minimal word-order model on held-out pages of our own OCR. -> data/out_minimal_order.json"""
import sys, json, pathlib, random, zlib, math
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.battery import battery, NAMES
import genre_wordorder as GW
OWN = GW.OWN
HELD = {k: v for k, v in OWN.items() if zlib.crc32(k.encode()) % 3 == 0}; TRAIN = {k: v for k, v in OWN.items() if k not in HELD}
def pooled(counter, minc=50):
    keep = {g for g, n in counter.items() if n >= minc}; return lambda g: g if g in keep else "*"
def fit(P, seeds=5):
    """observed/expected ratios; expected from within-page shuffles of the same pages"""
    fe, fs = Counter(), Counter()
    for ls in P.values():
        for l in ls:
            for w in l: fs[w[0]] += 1; fe[w[-1]] += 1
    S, E = pooled(fs), pooled(fe)
    def counts(PP):
        c, st, en = Counter(), Counter(), Counter()
        for ls in PP.values():
            for l in ls:
                if not l: continue
                st[S(l[0][0])] += 1; en[E(l[-1][-1])] += 1
                for a, b in zip(l, l[1:]): c[(E(a[-1]), S(b[0]))] += 1
        return c, st, en
    oc, ost, oen = counts(P); ec, est, een = Counter(), Counter(), Counter()
    rng = random.Random(0)
    for s in range(seeds):
        sh = {}
        for k, ls in P.items():
            w = [x for l in ls for x in l]; rng.shuffle(w); it = iter(w); sh[k] = [[next(it) for _ in l] for l in ls]
        c, st, en = counts(sh); ec.update(c); est.update(st); een.update(en)
    Es = sorted({e for e, _ in oc} | {e for e, _ in ec}); Ss = sorted({b for _, b in oc} | {b for _, b in ec})
    C = {(e, b): (oc[(e, b)] + 1) / (ec[(e, b)] / seeds + 1) for e in Es for b in Ss}
    Fs = {b: (ost[b] + 1) / (est[b] / seeds + 1) for b in Ss}; Fe = {e: (oen[e] + 1) / (een[e] / seeds + 1) for e in Es}
    return dict(C=C, Fs=Fs, Fe=Fe, S=S, E=E, n_params=len(C) + len(Fs) + len(Fe))
def generate(P, m, use_c, use_edge, seed):
    rng = random.Random(seed); out = {}
    for k, ls in P.items():
        bag = Counter(x for l in ls for x in l); page = []
        for l in ls:
            line, prev = [], None
            for j in range(len(l)):
                ws = list(bag.keys()); wt = np.array([bag[w] for w in ws], float)
                if use_c and prev is not None: wt *= np.array([m["C"].get((m["E"](prev[-1]), m["S"](w[0])), 1.0) for w in ws])
                if use_edge and len(l) >= 3 and j == 0: wt *= np.array([m["Fs2"].get(w[0], 1.0) for w in ws])
                if use_edge and len(l) >= 3 and j == len(l) - 1: wt *= np.array([m["Fe2"].get(w[-1], 1.0) for w in ws])
                w = ws[int(np.searchsorted(np.cumsum(wt) / wt.sum(), rng.random()))]
                line.append(w); prev = w; bag[w] -= 1
                if bag[w] == 0: del bag[w]
            page.append(line)
        out[k] = page
    return out
def edge_dist(P):
    st, en = Counter(), Counter()
    for ls in P.values():
        for l in ls:
            if len(l) >= 3: st[l[0][0]] += 1; en[l[-1][-1]] += 1
    return st, en
def calibrate(P, m, iters=4):
    """iterative proportional fitting of line-start / line-end glyph factors on TRAIN so that generated edge distributions match (bug fix
    after the first run failed its sanity check: S5/S6 are fitted quantities)."""
    ost, oen = edge_dist(P); m["Fs2"] = {g: 1.0 for g in ost}; m["Fe2"] = {g: 1.0 for g in oen}
    for it in range(iters):
        gs, ge = Counter(), Counter()
        for s in range(2):
            a, b = edge_dist(generate(P, m, True, True, 1000 + 10 * it + s)); gs.update(a); ge.update(b)
        ns, ne = sum(ost.values()), sum(oen.values()); gns, gne = sum(gs.values()), sum(ge.values())
        for g in m["Fs2"]: m["Fs2"][g] *= ((ost[g] + 1) / ns) / ((gs[g] / 1 + 1) / gns)
        for g in m["Fe2"]: m["Fe2"][g] *= ((oen[g] + 1) / ne) / ((ge[g] + 1) / gne)
    m["n_params"] = len(m["C"]) + len(m["Fs2"]) + len(m["Fe2"]); return m
if __name__ == "__main__":
    import os
    FOLD = int(os.environ.get("FOLD", 0)); HELD = {k: v for k, v in OWN.items() if zlib.crc32(k.encode()) % 3 == FOLD}; TRAIN = {k: v for k, v in OWN.items() if k not in HELD}
    m = calibrate(TRAIN, fit(TRAIN)); print("train pages", len(TRAIN), "held-out", len(HELD), "params", m["n_params"], flush=True)
    ref = battery(HELD); rng = random.Random(1); keys = list(HELD); boots = []
    for b in range(200): boots.append(battery({f"{k}#{i}": HELD[k] for i, k in enumerate(rng.choice(keys) for _ in keys)}, seed=b))
    bsd = {n: float(np.nanstd([x[n] for x in boots])) for n in NAMES}
    res = dict(ref=ref, boot_sd=bsd, n_params=m["n_params"], models={})
    for name, uc, ue in (("M0 page shuffle", False, False), ("M1 +coupling", True, False), ("M2 +line edges", False, True), ("M3 coupling+edges", True, True)):
        rs = [battery(generate(HELD, m, uc, ue, s), seed=s) for s in range(10)]
        if name == "M2 +line edges": pass
        mean = {n: float(np.mean([r[n] for r in rs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in rs])) for n in NAMES}
        tol = {n: 2 * math.sqrt(bsd[n] ** 2 + sd[n] ** 2) for n in NAMES}
        res["models"][name] = dict(mean=mean, sd=sd, tol=tol, within={n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}); print(name, "done", flush=True)
    m0 = res["models"]["M0 page shuffle"]["mean"]; m3 = res["models"]["M3 coupling+edges"]
    res["fraction_explained_M3"] = {n: (m3["mean"][n] - m0[n]) / (ref[n] - m0[n]) if abs(ref[n] - m0[n]) > 1e-9 else None for n in NAMES}
    res["order_explained"] = all(m3["within"][n] for n in NAMES[4:])
    json.dump(res, open(D / f"out_minimal_order_fold{FOLD}.json", "w"), indent=1)
    print(f"{'':20s}" + " ".join(f"{n.split('_')[0]:>8s}" for n in NAMES)); print(f"{'VMS held-out':20s}" + " ".join(f"{ref[n]:8.3f}" for n in NAMES))
    for k, v in res["models"].items(): print(f"{k:20s}" + " ".join(f"{v['mean'][n]:7.3f}{'' if v['within'][n] else '*'}" for n in NAMES))
    print(f"{'tol (M3)':20s}" + " ".join(f"{m3['tol'][n]:8.3f}" for n in NAMES))
    print(f"{'frac explained M3':20s}" + " ".join(f"{x:8.2f}" if x is not None else "       -" for x in res["fraction_explained_M3"].values()))
    print("ORDER EXPLAINED (S5-S12 all within tol):", res["order_explained"])
