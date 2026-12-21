"""G2x: self-citation (shootout.G2) extended to copy across pages. Parameters fixed a priori (NOTES 2026-11-21), not tuned:
a copied word's source is the recent lines (p 0.7 * 0.7), the earlier current page, or, with probability XP = 0.3, the previous WIN = 3 pages.
Pages are generated as one continuous sequence, so vocabulary drifts. Page shapes cycle the held-out page shapes."""
import sys, random, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import shootout as SH
XP, WIN = 0.3, 3
def G2x(seed, npages=240, xp=XP, win=WIN):
    rng = random.Random(seed); ds = list(SH.DDIST); dw = np.array([SH.DDIST[x] for x in ds], float); dw /= dw.sum()
    shapes = [lens for _, lens in SH.shape(rng)]; out = []
    for pi in range(npages):
        lens = shapes[pi % len(shapes)]; page = []; prevw = [w for p in out[-win:] for l in p for w in l]
        for n in lens:
            line = [SH.draw(rng, SH.FIRST)]
            for _ in range(n - 1):
                d = int(rng.choices(ds, weights=dw)[0]); recent = [w for l in page[-3:] for w in l]; earlier = [w for l in page for w in l]
                if d >= 4 or (not earlier and not prevw): w = SH.draw(rng, SH.MID)
                else:
                    if prevw and (rng.random() < xp or not earlier): src = rng.choice(prevw)
                    else: src = rng.choice(recent if recent and rng.random() < 0.7 else earlier)
                    w = SH.mutate(src, d, rng)
                line.append(w)
            page.append(line)
        out.append(page)
    return out
