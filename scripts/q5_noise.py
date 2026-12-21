"""POST HOC (NOTES 2026-11-23): Q5 scorecard with generator output corrupted by 7.3% one-glyph edits (the ZL-IT2a word disagreement rate). -> data/out_q5_noise.json"""
import sys, json, random, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
from q5_scorecard import m12, KEYS, score
GL = "acdehiklmnopqrsty"
def edit(pages, p, seed):
    r = random.Random(seed)
    def f(w):
        if r.random() >= p or not w: return w
        i = r.randrange(len(w)); return w[:i] + r.choice(GL) + w[i + 1:]
    return [(a, b, [[f(w) for w in l] for l in ls]) for a, b, ls in pages]
def timm(f):
    L = [l.split() for l in open(f) if not l.startswith("#") and l.strip()]; pg = [(f"p{i}", "x", L[i:i + 29]) for i in range(0, len(L), 29)]
    return pathlib.Path(f).stem, m12(edit(pg, 0.073, 1))
def gem(a):
    import p3_ruler as P3
    if not hasattr(P3, "GEN"): P3.setup()
    cfg, seed = a; sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF[1::2], P3.OBS, copy_prob=cfg[0], mutate_prob=cfg[1], lag1_exact_avoid=cfg[2], seed=seed)
    return a, m12(edit(sp, 0.073, seed))
if __name__ == "__main__":
    ref = json.load(open(R / "data/out_q5_scorecard_timm.json")); full, tol = ref["full"], ref["tol"]; od = json.load(open(R / "data/out_q5_scorecard.json"))["odd"]
    files = sorted(str(f) for f in (R / "data/timm_port").glob("*_35k.txt"))
    cfgs = [tuple(t["cfg"]) for t in json.load(open(R / "data/out_q5_scorecard.json"))["test_odd"]]
    with ProcessPoolExecutor(10) as ex:
        T = dict(ex.map(timm, files)); Gm = list(ex.map(gem, [(c, s) for c in cfgs for s in (42, 43, 44)]))
    out = {"timm": {}, "gemini": {}}
    for sc in ("page", "position"):
        rs = [v for k, v in T.items() if k.startswith(sc)]; m = {k: float(np.mean([r[k] for r in rs])) for k in KEYS}; _, ins = score(m, full, tol)
        out["timm"][sc] = dict(mean=m, inside=ins); print(f"TIMM {sc} +noise: {len(ins)}/12 missing {[k for k in KEYS if k not in ins]}", {k: round(m[k], 4) for k in ("S3_hapax", "S10_redup", "LP_P", "LP_S", "XC", "R1", "EDGE")})
    for c in cfgs:
        rs = [st for (cc, s), st in Gm if cc == c]; m = {k: float(np.mean([r[k] for r in rs])) for k in KEYS}; _, ins = score(m, od, tol)
        out["gemini"][str(c)] = dict(mean=m, inside=ins); print(f"GEMINI {c} +noise (odd): {len(ins)}/12 missing {[k for k in KEYS if k not in ins]}")
    json.dump(out, open(R / "data/out_q5_noise.json", "w"), indent=1)
