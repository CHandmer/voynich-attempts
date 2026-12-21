"""POST-HOC 2 (advisor, 2026-11-26): V2 with a layout-matched null. Partner line drawn from another page (same Currier hand for VMS),
with the same word count and character length within +-3 of the real source line; 95% interval by bootstrap over pages (200).
Applied to VMS, the 5 Timm-page runs and the 10 naturals. -> data/out_vert_copy_posthoc2.json. python -I."""
import sys, json, random, pathlib, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import vert_copy_audit as V
NB = 200
def page_terms(pages, grp, rng, ndraw=20):
    """Per page: (sum obs triads, sum matched-null triads averaged over ndraw, n)."""
    idx = collections.defaultdict(list)
    for p, pg in enumerate(pages):
        for l in pg: idx[(grp[p], len(l))].append((p, len(" ".join(l)), l))
    out = []
    for p, pg in enumerate(pages):
        so = sn = n = 0.0
        for t in range(1, len(pg)):
            for s in range(t):
                a, b = V.triads(pg[s], pg[t])
                if not b: continue
                L = len(" ".join(pg[s])); cand = [l for q, c, l in idx[(grp[p], len(pg[s]))] if q != p and abs(c - L) <= 3]
                if not cand: continue
                nn = 0.0; k = 0
                for _ in range(ndraw):
                    x, y = V.triads(rng.choice(cand), pg[t])
                    if y: nn += x / y; k += 1
                if not k: continue
                so += a; sn += nn / k * b; n += b
        out.append((so, sn, n))
    return np.array(out)
def job(name):
    if name == "VMS":
        import byear_curB2 as B
        fs = [f for f in B.ZL if any(l.locus_type == "P" and l.words for l in f.loci)]
        pages = [[list(l.words) for l in f.loci if l.locus_type == "P" and l.words] for f in fs]; grp = [f.meta.get("L") for f in fs]
    else: pages = [pg for pg in V.text(name) if len(pg) >= 2]; grp = [0] * len(pages)
    T = page_terms(pages, grp, random.Random(5)); rng = np.random.default_rng(0)
    est = lambda M: (M[:, 0].sum() - M[:, 1].sum()) / M[:, 2].sum()
    bs = [est(T[rng.integers(0, len(T), len(T))]) for _ in range(NB)]
    r = dict(V2m=float(est(T)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), n=float(T[:, 2].sum()))
    if name == "VMS":
        g = np.array([x for x in grp])
        for L in ("A", "B"): M = T[g == L]; bb = [est(M[rng.integers(0, len(M), len(M))]) for _ in range(NB)]; r[L] = [float(est(M)), float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]
    return name, r
if __name__ == "__main__":
    names = ["VMS"] + [f"timm:page:{s}" for s in V.SEEDS] + V.NATS; res = {}
    with ProcessPoolExecutor(2) as ex:
        for n, r in ex.map(job, names): res[n] = r; print(n, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    json.dump(res, open(R / "data/out_vert_copy_posthoc2.json", "w"), indent=1)
