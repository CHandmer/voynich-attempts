"""Post-hoc checks (advisor) on the minimal-model S9 residual, 3 folds:
 A  M3 with the coupling table C also calibrated by iterative proportional fitting on TRAIN (was single-pass)
 B  M3-cal with a richer boundary unit: last-2 glyphs -> first-2 glyphs (pooled if < 30 tokens), calibrated
 P1/P2 parameter-free position nulls: within each page, words shuffled among lines keeping position-from-start (P1) / position-from-end (P2)
 plus S9-adj: MI excess over ORIGINAL adjacent pairs where both words > 2 glyphs (no new adjacencies). -> data/out_minimal_order_checks.json"""
import sys, json, pathlib, random, zlib, math
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.battery import battery, NAMES, _mi
import minimal_order_model as MM
OWN = MM.OWN
def keyfns(P, n):
    cs, ce = Counter(), Counter()
    for v in P.values():
        for l in v:
            for w in l: cs[w[:n]] += 1; ce[w[-n:]] += 1
    S = {k for k, c in cs.items() if c >= 30}; E = {k for k, c in ce.items() if c >= 30}
    return (lambda w: w[-n:] if w[-n:] in E else "*" + w[-1]), (lambda w: w[:n] if w[:n] in S else w[0] + "*")
def gen(P, C, kE, kS, Fs, Fe, seed):
    rng = random.Random(seed); out = {}
    for k, ls in P.items():
        bag = Counter(x for l in ls for x in l); page = []
        for l in ls:
            line, prev = [], None
            for j in range(len(l)):
                ws = list(bag); wt = np.array([bag[w] for w in ws], float)
                if prev is not None: ke = kE(prev); wt *= np.array([C.get((ke, kS(w)), 1.0) for w in ws])
                if len(l) >= 3 and j == 0: wt *= np.array([Fs.get(w[0], 1.0) for w in ws])
                if len(l) >= 3 and j == len(l) - 1: wt *= np.array([Fe.get(w[-1], 1.0) for w in ws])
                w = ws[int(np.searchsorted(np.cumsum(wt) / wt.sum(), rng.random()))]; line.append(w); prev = w; bag[w] -= 1
                if bag[w] == 0: del bag[w]
            page.append(line)
        out[k] = page
    return out
def counts(P, kE, kS):
    c, st, en = Counter(), Counter(), Counter()
    for v in P.values():
        for l in v:
            if len(l) >= 3: st[l[0][0]] += 1; en[l[-1][-1]] += 1
            for a, b in zip(l, l[1:]): c[(kE(a), kS(b))] += 1
    return c, st, en
def calibrate(P, kE, kS, iters=6):
    oc, ost, oen = counts(P, kE, kS); C = defaultdict(lambda: 1.0); Fs = {g: 1.0 for g in ost}; Fe = {g: 1.0 for g in oen}; C = {k: 1.0 for k in oc}
    for it in range(iters):
        gc, gs, ge = Counter(), Counter(), Counter()
        for s in range(2):
            a, b, c = counts(gen(P, C, kE, kS, Fs, Fe, 2000 + 10 * it + s), kE, kS); gc.update(a); gs.update(b); ge.update(c)
        nc, gnc = sum(oc.values()), sum(gc.values())
        for k in set(oc) | set(gc): C[k] = C.get(k, 1.0) * ((oc[k] + 0.5) / nc) / ((gc[k] + 0.5) / gnc)
        for g in Fs: Fs[g] *= ((ost[g] + 1) / sum(ost.values())) / ((gs[g] + 1) / sum(gs.values()))
        for g in Fe: Fe[g] *= ((oen[g] + 1) / sum(oen.values())) / ((ge[g] + 1) / sum(ge.values()))
    return C, Fs, Fe
def posnull(P, seed, from_end):
    rng = random.Random(seed); out = {}
    for k, ls in P.items():
        slots = defaultdict(list)
        for i, l in enumerate(ls):
            for j, w in enumerate(l): slots[(len(l) - 1 - j) if from_end else j].append(w)
        for v in slots.values(): rng.shuffle(v)
        it = {p: iter(v) for p, v in slots.items()}
        out[k] = [[next(it[(len(l) - 1 - j) if from_end else j]) for j in range(len(l))] for l in ls]
    return out
def s9adj(P, seed=0):
    """MI excess over original adjacent pairs with both words > 2 glyphs (top-50 of such words, else UNK); null = shuffle the
    right-hand members among these pairs"""
    prs = [(a, b) for v in P.values() for l in v for a, b in zip(l, l[1:]) if len(a) > 2 and len(b) > 2]
    top = {w for w, _ in Counter([a for a, _ in prs] + [b for _, b in prs]).most_common(50)}; f = lambda w: w if w in top else "UNK"
    real = _mi([(f(a), f(b)) for a, b in prs]); rng = random.Random(seed); rs = [b for _, b in prs]; sh = []
    for _ in range(5): rng.shuffle(rs); sh.append(_mi([(f(a), f(b)) for (a, _), b in zip(prs, rs)]))
    return real - float(np.mean(sh))
if __name__ == "__main__":
    import os; res = {}
    for fold in range(3):
        HELD = {k: v for k, v in OWN.items() if zlib.crc32(k.encode()) % 3 == fold}; TRAIN = {k: v for k, v in OWN.items() if k not in HELD}
        r = {"VMS": dict(battery(HELD), S9adj=s9adj(HELD))}
        for name, n in (("A M3 calibrated (1-glyph)", 1), ("B M3 calibrated (2-glyph)", 2)):
            kE, kS = keyfns(TRAIN, n); C, Fs, Fe = calibrate(TRAIN, kE, kS)
            tr = [battery(gen(TRAIN, C, kE, kS, Fs, Fe, s), seed=s)["S8_cross_space_mi"] for s in range(2)]
            rs = [gen(HELD, C, kE, kS, Fs, Fe, s) for s in range(6)]; bs = [battery(x, seed=i) for i, x in enumerate(rs)]
            r[name] = {nm: float(np.mean([b[nm] for b in bs])) for nm in NAMES}; r[name]["S9adj"] = float(np.mean([s9adj(x) for x in rs]))
            r[name]["S8_train_model"] = float(np.mean(tr)); r[name]["S8_train_vms"] = battery(TRAIN)["S8_cross_space_mi"]; r[name]["n_params"] = len(C) + len(Fs) + len(Fe)
        for name, fe in (("P1 position-from-start null", False), ("P2 position-from-end null", True)):
            rs = [posnull(HELD, s, fe) for s in range(6)]; bs = [battery(x, seed=i) for i, x in enumerate(rs)]
            r[name] = {nm: float(np.mean([b[nm] for b in bs])) for nm in NAMES}; r[name]["S9adj"] = float(np.mean([s9adj(x) for x in rs]))
        res[fold] = r; print(f"--- fold {fold}", flush=True)
        for k, v in r.items():
            extra = f"  S8 train: model {v['S8_train_model']:.3f} vms {v['S8_train_vms']:.3f} params {v['n_params']}" if "S8_train_model" in v else ""
            print(f"  {k:30s} S5 {v['S5_line_start']:.3f} S6 {v['S6_line_end']:.3f} S7 {v['S7_gradient']:.3f} S8 {v['S8_cross_space_mi']:.3f} S9 {v['S9_top50_mi']:.3f} S9adj {v['S9adj']:.3f} S12 {v['S12_sameline_ratio']:.3f}{extra}", flush=True)
    json.dump(res, open(D / "out_minimal_order_checks.json", "w"), indent=1)
