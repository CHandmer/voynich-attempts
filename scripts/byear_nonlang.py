"""Pre-registered (NOTES 2026-11-25): the by-ear transform applied to non-language streams, to see whether 6/8 held out is special to languages.
Same fit/held-out procedure as port_languages.job_be. -> data/out_byear_nonlang.json. python -I."""
import sys, json, random, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pathlib
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import port_languages as PL
N = PL.N
SHUF = ["Latin", "English", "German", "Turkish", "Hindi", "Arabic", "Swahili-NT", "Malayalam", "Indonesian", "Russian"]
def stream(name):
    if name.startswith("shuf:"):
        ws, _ = PL.load(name[5:]); ws = list(ws[:2 * N]); random.Random(0).shuffle(ws); return ws
    if name.startswith("gemini:"):
        import p3_ruler as P3; P3.setup(); kw = {} if name == "gemini:defaults" else dict(copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0); out = []
        for sd in (42, 43, 44):
            sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=sd, **kw); out += [w for _, _, ls in sp for l in ls for w in l]
        return out
    if name == "G2x":
        import gen_crosspage as GC; return [w for sd in (0, 1, 2) for pg in GC.G2x(sd) for l in pg for w in l]
    if name == "vms_iid":
        from ivtff_parser import RAW_DIR, parse_ivtff
        ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
        c = collections.Counter(w for f in ZL for l in f.loci if l.locus_type == "P" and l.words for w in l.words); ks = list(c)
        return random.Random(0).choices(ks, weights=[c[k] for k in ks], k=2 * N)
    raise KeyError(name)
def job(name):
    ws = stream(name); assert len(ws) >= 2 * N, (name, len(ws))
    tr = [(P, PL.byear(ws, P, 0, 0)) for P in PL.GRID]; P, st = min(tr, key=lambda x: PL.fitscore(x[1]))
    H = [PL.byear(ws, P, s, N) for s in (1, 2, 3)]; held = {k: float(np.mean([h[k] for h in H])) for k in PL.KEYS}
    return name, dict(words=len(ws), best=P, train=st, train_in=PL.inside(st), held=held, held_in=PL.inside(held), aw=PL.stats(ws))
if __name__ == "__main__":
    names = ["gemini:defaults", "gemini:best", "G2x", "vms_iid"] + ["shuf:" + l for l in SHUF]
    out = {}
    with ProcessPoolExecutor(2) as ex:
        for k, v in ex.map(job, names):
            out[k] = v; print(k, v["best"], len(v["held_in"]), sorted(set(PL.KEYS) - set(v["held_in"])), flush=True)
    json.dump(out, open(PL.D / "out_byear_nonlang.json", "w"), indent=1, default=float)
