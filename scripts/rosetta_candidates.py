"""Pre-registered (NOTES.md) Rosetta candidate step: choose A-only -> B-only best matches on H1 (A1 vs B1) by M3-residual profile, validate on H2
(A2 vs B2): mean cosine of chosen pairs vs 99th percentile of random re-pairings. -> data/out_rosetta_candidates.json"""
import sys, json, pathlib, zlib
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import rosetta_ab as RA, minimal_order_types as MT
OWN = RA.OWN
def prof(SA, SB):
    oA, eA, nA, _ = SA.agg(SA.keys); oB, eB, nB, _ = SB.agg(SB.keys)
    vA = sorted(w for w, c in nA.items() if c >= 10); vB = sorted(w for w, c in nB.items() if c >= 10)
    anchors = sorted(w for w in set(vA) & set(vB) if nA[w] >= 15 and nB[w] >= 15)
    nz = lambda M: M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-12)
    XA = nz(RA.matrices(oA, eA, vA, anchors, "resid")).reshape(len(vA), -1); XB = nz(RA.matrices(oB, eB, vB, anchors, "resid")).reshape(len(vB), -1)
    XA /= np.linalg.norm(XA, axis=1, keepdims=True) + 1e-12; XB /= np.linalg.norm(XB, axis=1, keepdims=True) + 1e-12
    return dict(zip(vA, XA)), dict(zip(vB, XB)), len(anchors), anchors
if __name__ == "__main__":
    T, _ = MT.page_types(OWN); h = lambda k: zlib.crc32(k.encode())
    cA = Counter(w for k, v in OWN.items() if T[k] == 0 for l in v for w in l); cB = Counter(w for k, v in OWN.items() if T[k] == 1 for l in v for w in l)
    Aonly = {w for w, c in cA.items() if len(w) > 2 and c >= 15 and cB[w] <= 2}; Bonly = {w for w, c in cB.items() if len(w) > 2 and c >= 15 and cA[w] <= 2}
    Ak = sorted([k for k in OWN if T[k] == 0], key=h); Bk = sorted([k for k in OWN if T[k] == 1], key=h)
    S = {nm: RA.Side({k: OWN[k] for k in ks}, 700 + i) for i, (nm, ks) in enumerate((("A1", Ak[0::2]), ("B1", Bk[0::2]), ("A2", Ak[1::2]), ("B2", Bk[1::2])))}
    pA1, pB1, n1, an1 = prof(S["A1"], S["B1"]); pA2, pB2, n2, an2 = prof(S["A2"], S["B2"])
    qa = sorted(w for w in Aonly if w in pA1 and w in pA2); cb = sorted(w for w in Bonly if w in pB1 and w in pB2)
    # H1 profiles and H2 profiles use different anchor sets; compare within half only (cosine computed inside each half)
    def cos(pa, pb, a, b): return float(pa[a] @ pb[b])
    pairs = {a: max(cb, key=lambda b: cos(pA1, pB1, a, b)) for a in qa}
    real = float(np.mean([cos(pA2, pB2, a, b) for a, b in pairs.items()]))
    rng = np.random.default_rng(0); null = [float(np.mean([cos(pA2, pB2, a, b) for a, b in zip(qa, rng.choice(cb, len(qa)))])) for _ in range(1000)]
    out = dict(n_Aonly=len(qa), n_Bonly=len(cb), anchors=[n1, n2], pairs=pairs, H2_mean_cos=real, null_mean=float(np.mean(null)), null_p99=float(np.percentile(null, 99)),
               p=float(np.mean(np.array(null) >= real)), passed=bool(real > np.percentile(null, 99)),
               per_pair_H2={f"{a}->{b}": round(cos(pA2, pB2, a, b), 3) for a, b in pairs.items()})
    print(json.dumps(out, indent=1)); json.dump(out, open(D / "out_rosetta_candidates.json", "w"), indent=1)
