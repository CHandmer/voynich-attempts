"""Pre-registered (NOTES 2026-11-26): V2 layout-matched replication on our own OCR vs ZL (both with hand-pooled null). python -I."""
import sys, json, random, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import vert_copy_posthoc2 as P2
def run(pages):
    pages = [pg for pg in pages if len(pg) >= 2]; T = P2.page_terms(pages, [0] * len(pages), random.Random(5)); rng = np.random.default_rng(0)
    est = lambda M: (M[:, 0].sum() - M[:, 1].sum()) / M[:, 2].sum(); bs = [est(T[rng.integers(0, len(T), len(T))]) for _ in range(P2.NB)]
    return [float(est(T)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(pages)]
if __name__ == "__main__":
    import genre_wordorder as GW, byear_curB2 as B
    own = [[list(l) for l in GW.OWN[k] if l] for k in sorted(GW.OWN)]
    zl = [[list(l.words) for l in f.loci if l.locus_type == "P" and l.words] for f in B.ZL if any(l.locus_type == "P" and l.words for l in f.loci)]
    out = dict(own=run(own), zl_pooled=run(zl)); out["verdict"] = "replicates" if out["own"][1] > 0 else "does not replicate"
    print(out, flush=True); json.dump(out, open(R / "data/out_vert_copy_own.json", "w"), indent=1)
