"""Pre-registered 2026-11-20 (NOTES): f68r3 seven-star cluster vs the Pleiades, Procrustes over all correspondences. -> data/out_pleiades.json"""
import json, math, itertools, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
import sys; sys.path.insert(0, str(R / "scripts"))
from star_layout import cat, xyz
DRAW = np.array([[5261.6, 1285.8], [5315.4, 1316.3], [5230.8, 1330.6], [5272.6, 1337.7], [5260.4, 1378.6], [5209.3, 1382.1], [5318.2, 1386.4]])
DRAW[:, 1] *= -1                                      # image y down -> up
PERMS = np.array(list(itertools.permutations(range(7))))
def norm(P): P = P - P.mean(0); return P / np.linalg.norm(P)
def d(A, B):
    """least Procrustes distance between point sets A, B (7x2) over correspondences, rotations and reflections"""
    A = norm(A); Bp = np.stack([norm(B)[p] for p in PERMS])                  # (5040, 7, 2)
    best = np.inf
    for refl in (1, -1):
        Bq = Bp * np.array([1, refl])
        M = np.einsum("ij,pik->pjk", A, Bq); s = np.linalg.svd(M, compute_uv=False).sum(1)   # optimal rotation+scale
        best = min(best, float(np.sqrt(max(0.0, 1 - s.max() ** 2))))
    return best
def proj(sel, v):
    e1 = np.cross(v, [0, 0, 1]); e1 /= np.linalg.norm(e1); e2 = np.cross(v, e1); P = xyz[sel]
    return np.c_[(P @ e1) / (P @ v), (P @ e2) / (P @ v)]
def group(v, rho):
    cosang = xyz @ v; idx = np.where(cosang > math.cos(math.radians(rho)))[0]
    return idx[np.argsort(cat[idx, 2])][:7] if len(idx) >= 7 else None
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    eta = np.argmin(np.abs(cat[:, 2] - 2.87) + 10 * (np.abs(np.degrees(cat[:, 0]) - 56.87) > 1))   # Alcyone (eta Tau), V 2.87, RA 56.87 deg
    v0 = xyz[eta]; pl = group(v0, 1.5); PL = proj(pl, v0); print("Pleiades V mags:", cat[pl, 2])
    d0 = d(DRAW, PL); print(f"drawing vs Pleiades: d = {d0:.3f}")
    # fixed 2026-11-21 (no result had been printed): disc radius = the drawing's own max centroid distance, min spacing = 0.9 x the drawing's,
    # restart a draw after 200 failed placements (the first version used a disc smaller than the drawing and never finished)
    dd = np.linalg.norm(DRAW[:, None] - DRAW[None], axis=2); np.fill_diagonal(dd, np.inf)
    Rd = np.linalg.norm(DRAW - DRAW.mean(0), axis=1).max(); rmin = 0.9 * dd.min() / Rd
    A = []
    while len(A) < 10000:
        P, fails = [], 0
        while len(P) < 7 and fails < 200:
            q = rng.uniform(-1, 1, 2)
            if np.hypot(*q) <= 1 and all(np.hypot(*(q - p)) >= rmin for p in P): P.append(q)
            else: fails += 1
        if len(P) == 7: A.append(d(np.array(P), PL))
        if len(A) % 1000 == 0 and len(P) == 7: print("null A", len(A), flush=True)
    A = np.array(A); pA = float((1 + (A <= d0).sum()) / (1 + len(A))); print(f"null A (random even 7-point clusters vs Pleiades): mean d {A.mean():.3f}, p_A = {pA:.4f}")
    B = []
    while len(B) < 5000:
        v = rng.normal(size=3); v /= np.linalg.norm(v); rho = rng.uniform(1, 15); g = group(v, rho)
        if g is None or len(set(g) & set(pl)) >= 4: continue
        B.append(d(DRAW, proj(g, v)))
    B = np.array(B); pB = float((1 + (B <= d0).sum()) / (1 + len(B))); print(f"null B (other sky groups vs drawing): mean d {B.mean():.3f}, p_B = {pB:.4f}")
    print("VERDICT:", "geometric match" if pA < 0.05 and pB < 0.05 else "no geometric match")
    json.dump(dict(d=d0, pA=pA, pB=pB, nullA_mean=float(A.mean()), nullB_mean=float(B.mean()), pleiades_V=cat[pl, 2].tolist()), open(D / "out_pleiades.json", "w"), indent=1)
