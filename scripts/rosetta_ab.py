"""Pre-registered (NOTES.md): internal Rosetta stone between A-like and B-like pages? Context profiles as residuals against the per-side calibrated
2-glyph M3; identity recovery of shared words (MRR) vs permutation null; within-type power gate; token-matched comparisons; page bootstrap
(per-page observed and model-expected counts are precomputed, bootstraps resample pages). -> data/out_rosetta_ab.json"""
import sys, json, pathlib, zlib
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_checks as MC, minimal_order_types as MT
OWN = MC.OWN; NREP = 5

def filt(P): return {k: [[w for w in l if len(w) > 2] for l in v] for k, v in P.items()}
def page_counts(lines):
    """per-page Counter over (block, w, neighbour) and word counts"""
    c, n = Counter(), Counter()
    for l in lines:
        for i, w in enumerate(l):
            n[w] += 1
            if i > 0: c[(0, w, l[i - 1])] += 1
            if i + 1 < len(l): c[(1, w, l[i + 1])] += 1
            for j, x in enumerate(l):
                if abs(i - j) >= 2: c[(2, w, x)] += 1
    return c, n
class Side:
    def __init__(self, P, seed):
        self.keys = sorted(P); kE, kS = MC.keyfns(P, 2); C, Fs, Fe = MC.calibrate(P, kE, kS)
        G = [MC.gen(P, C, kE, kS, Fs, Fe, seed + s) for s in range(NREP)]; F = filt(P); FG = [filt(g) for g in G]
        self.obs, self.n, self.exp = {}, {}, {}
        for k in self.keys:
            self.obs[k], self.n[k] = page_counts(F[k]); e = Counter()
            for g in FG: e.update(page_counts(g[k])[0])
            self.exp[k] = {kk: v / NREP for kk, v in e.items()}
        self.m3 = {k: page_counts(FG[0][k])[0] for k in self.keys}   # one model reordering as pseudo-data (raw-profile floor)
    def agg(self, keys):
        o, e, n, m = Counter(), Counter(), Counter(), Counter()
        for k in keys: o.update(self.obs[k]); e.update(self.exp[k]); n.update(self.n[k]); m.update(self.m3[k])
        return o, e, n, m
def matrices(o, e, vocab, anchors, mode):
    ai = {a: i for i, a in enumerate(anchors)}; A = len(anchors) + 1; vi = {w: i for i, w in enumerate(vocab)}
    O = np.zeros((len(vocab), 3, A)); E = np.zeros_like(O)
    for (b, w, x), v in o.items():
        if w in vi: O[vi[w], b, ai.get(x, A - 1)] += v
    if mode == "resid":
        for (b, w, x), v in e.items():
            if w in vi: E[vi[w], b, ai.get(x, A - 1)] += v
        return np.log((O + 1) / (E + 1))
    tot = O.sum((0, 2), keepdims=True); rw = O.sum(2, keepdims=True); cl = O.sum(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"): pm = np.log(O * tot / (rw * cl))
    return np.where(np.isfinite(pm) & (pm > 0), pm, 0.0)
def ranks(XA, vA, XB, vB, queries, anchors):
    """rank matrix: for each query (row), rank of every B candidate (cols) after removing the query's anchor column"""
    ai = {a: i for i, a in enumerate(anchors)}; RK = np.zeros((len(queries), len(vB)), int); tgt = np.array([vB.index(q) for q in queries])
    for r, q in enumerate(queries):
        a = XA[vA.index(q)].copy(); B = XB.copy(); a[:, ai[q]] = 0; B[:, :, ai[q]] = 0
        nz = lambda M: M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-12)
        a = nz(a).ravel(); B = nz(B).reshape(len(vB), -1); s = B @ a / (np.linalg.norm(B, axis=1) * np.linalg.norm(a) + 1e-12)
        RK[r] = np.argsort(np.argsort(-s)) + 1
    return RK, tgt
def mrr(RK, tgt): return float(np.mean(1.0 / RK[np.arange(len(tgt)), tgt]))
def compare(SA, kA, SB, kB, mode, rng, nperm=200, src="obs"):
    oA, eA, nA, mA = SA.agg(kA); oB, eB, nB, mB = SB.agg(kB)
    if src == "m3": oA, oB = mA, mB
    vA = sorted(w for w, c in nA.items() if c >= 10); vB = sorted(w for w, c in nB.items() if c >= 10)
    anchors = sorted(w for w in set(vA) & set(vB) if nA[w] >= 15 and nB[w] >= 15)
    XA, XB = matrices(oA, eA, vA, anchors, mode), matrices(oB, eB, vB, anchors, mode)
    RK, tgt = ranks(XA, vA, XB, vB, anchors, anchors); real = mrr(RK, tgt)
    null = [mrr(RK, rng.permutation(tgt)) for _ in range(nperm)]
    return dict(mrr=real, null_mean=float(np.mean(null)), null_p99=float(np.percentile(null, 99)), n_queries=len(anchors), n_candA=len(vA), n_candB=len(vB),
                top1=float(np.mean(RK[np.arange(len(tgt)), tgt] == 1)))
def tokens(S, keys): return sum(sum(S.n[k].values()) for k in keys)
def take(S, keys, target):
    out, t = [], 0
    for k in keys:
        if t >= target: break
        out.append(k); t += sum(S.n[k].values())
    return out
if __name__ == "__main__":
    T, _ = MT.page_types(OWN); rng = np.random.default_rng(0)
    h = lambda k: zlib.crc32(k.encode())
    Akeys = sorted([k for k in OWN if T[k] == 0], key=h); Bkeys = sorted([k for k in OWN if T[k] == 1], key=h)
    A1, A2 = Akeys[0::2], Akeys[1::2]; B1, B2 = Bkeys[0::2], Bkeys[1::2]
    # each half / side gets its own M3 (calibrated on exactly the pages it is compared with)
    sides = {}
    def side(name, keys):
        if name not in sides: sides[name] = Side({k: OWN[k] for k in keys}, 300 + len(sides)); print("built", name, len(keys), flush=True)
        return sides[name]
    SA = side("A", Akeys); nAtok = tokens(SA, Akeys)
    SB1, SB2 = side("B1", B1), side("B2", B2)
    b1 = take(SB1, B1, nAtok); b2 = take(SB2, B2, nAtok)
    SBs = side("Bsub", b1); SBs2 = side("Bsub2", b2)
    SA1, SA2 = side("A1", A1), side("A2", A2); ha = tokens(SA1, A1)
    SB1h, SB2h = side("B1h", take(SB1, B1, ha)), side("B2h", take(SB2, B2, ha))
    comps = {"(a) B1 <-> B2 ~9.4k": (SBs, sorted(SBs.keys), SBs2, sorted(SBs2.keys)),
             "(b) A <-> Bsub ~9.4k": (SA, Akeys, SBs, sorted(SBs.keys)),
             "(c) A1 <-> A2 ~4.7k": (SA1, A1, SA2, A2),
             "(c) B1h <-> B2h ~4.7k": (SB1h, sorted(SB1h.keys), SB2h, sorted(SB2h.keys)),
             "(c) A1 <-> B1h ~4.7k": (SA1, A1, SB1h, sorted(SB1h.keys))}
    out = {}
    for nm, (X, kx, Y, ky) in comps.items():
        r = {"tokens": [tokens(X, kx), tokens(Y, ky)]}
        r["resid"] = compare(X, kx, Y, ky, "resid", rng)
        r["raw"] = compare(X, kx, Y, ky, "raw", rng); r["raw_m3_floor"] = compare(X, kx, Y, ky, "raw", rng, src="m3")
        bs = []
        for b in range(100):
            bx = list(rng.choice(kx, len(kx))); by = list(rng.choice(ky, len(ky)))
            c = compare(X, bx, Y, by, "resid", rng, nperm=20); bs.append(c["mrr"] - c["null_mean"])
        r["resid_excess"] = r["resid"]["mrr"] - r["resid"]["null_mean"]; r["resid_excess_se"] = float(np.std(bs))
        out[nm] = r
        print(f"{nm:24s} tok {r['tokens']}  resid MRR {r['resid']['mrr']:.3f} (null {r['resid']['null_mean']:.3f}, p99 {r['resid']['null_p99']:.3f}; "
              f"excess {r['resid_excess']:.3f}±{r['resid_excess_se']:.3f}; q {r['resid']['n_queries']}, cand {r['resid']['n_candB']})  "
              f"raw {r['raw']['mrr']:.3f} vs M3-floor {r['raw_m3_floor']['mrr']:.3f}", flush=True)
    a = out["(a) B1 <-> B2 ~9.4k"]["resid"]; gate = a["mrr"] > a["null_p99"]; out["gate"] = bool(gate)
    if gate:
        out["E_9k"] = out["(b) A <-> Bsub ~9.4k"]["resid_excess"] / out["(a) B1 <-> B2 ~9.4k"]["resid_excess"]
        out["E_4k"] = out["(c) A1 <-> B1h ~4.7k"]["resid_excess"] / out["(c) B1h <-> B2h ~4.7k"]["resid_excess"]
    print("gate", gate, {k: v for k, v in out.items() if k.startswith("E_")})
    json.dump(out, open(D / "out_rosetta_ab.json", "w"), indent=1)
