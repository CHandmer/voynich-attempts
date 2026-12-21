"""POST HOC (NOTES 2026-11-23): realistic reading noise. A misread word becomes an attested word one edit away with prob 0.67 (the share measured on real ZL-IT2a disagreements), otherwise a one-glyph edit. Rates 3.7% and 7.3%. -> data/out_q5_noise_real.json"""
import sys, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
from q5_scorecard import m12, KEYS, score
GL = "acdehiklmnopqrsty"
def neigh(vocab):
    by = collections.defaultdict(list)
    for w in vocab:
        for i in range(len(w)): by[w[:i] + "_" + w[i + 1:]].append(w)
    return by
def noisy(pages, p, seed, pa=0.67):
    r = random.Random(seed); cnt = collections.Counter(w for _, _, ls in pages for l in ls for w in l); by = neigh(cnt)
    def f(w):
        if r.random() >= p or not w: return w
        if r.random() < pa:
            c = [v for i in range(len(w)) for v in by[w[:i] + "_" + w[i + 1:]] if v != w]
            if c: return r.choice(c)
        i = r.randrange(len(w)); return w[:i] + r.choice(GL) + w[i + 1:]
    return [(a, b, [[f(w) for w in l] for l in ls]) for a, b, ls in pages]
def job(a):
    f, p = a; L = [l.split() for l in open(f) if not l.startswith("#") and l.strip()]; pg = [(f"p{i}", "x", L[i:i + 29]) for i in range(0, len(L), 29)]
    return pathlib.Path(f).stem, p, m12(noisy(pg, p, 1))
if __name__ == "__main__":
    ref = json.load(open(R / "data/out_q5_scorecard_timm.json")); full, tol = ref["full"], ref["tol"]
    files = sorted(str(f) for f in (R / "data/timm_port").glob("*_35k.txt"))
    with ProcessPoolExecutor(10) as ex: res = list(ex.map(job, [(f, p) for f in files for p in (0.037, 0.073)]))
    out = {}
    for sc in ("page", "position"):
        for p in (0.037, 0.073):
            rs = [st for k, pp, st in res if k.startswith(sc) and pp == p]; m = {k: float(np.mean([r[k] for r in rs])) for k in KEYS}; _, ins = score(m, full, tol)
            out[f"{sc} {p}"] = dict(mean=m, inside=ins); print(f"TIMM {sc} noise {p}: {len(ins)}/12 S3 {m['S3_hapax']:.3f} missing {[k for k in KEYS if k not in ins]}")
    json.dump(out, open(R / "data/out_q5_noise_real.json", "w"), indent=1)
