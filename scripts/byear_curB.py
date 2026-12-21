"""Pre-registered (NOTES 2026-11-25): by-ear languages vs a single-dialect reference (Currier B), size-matched; fit on 6 stats, S2/S11u held out.
-> data/out_byear_curB.json. python -I."""
import sys, json, random, pathlib, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import port_languages as PL, variant_spelling as VS
from heldout_pairs_v2 import wrapped
from ivtff_parser import RAW_DIR, parse_ivtff
K = PL.KEYS; FIT = ["XC", "XW", "S3_hapax", "S9_top50_mi", "S10_redup", "S12u"]
ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
PG = lambda fs: [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in fs]
BP = PG([f for f in ZL if f.meta.get("L") == "B"]); AP = PG([f for f in ZL if f.meta.get("L") == "A"])
NB = sum(len(l) for p in BP for l in p); REF = PL.stats_pages(BP); TOL = {k: PL.TOL[k] * math.sqrt(35000 / NB) for k in K}
def ins(st): return [k for k in K if abs(st[k] - REF[k]) <= TOL[k]]
def fit6(st): return sum(min(abs(st[k] - REF[k]) / TOL[k], 5) for k in FIT)
def be(words, P, seed, start):
    v, lam, r, rho = P; z = 3; rng = random.Random(seed); src = words[start:start + NB]; W = VS.make_writer([src], lam); nw = [1 / (k + 1) for k in range(z)]; out = []
    for w in src:
        if rng.random() < r:
            out.append(f"#N{rng.choices(range(z), nw)[0]}")
            while rng.random() < rho: out.append(f"#N{rng.choices(range(z), nw)[0]}")
        out.append(rng.choice(W(w)) if rng.random() < v else w)
    return PL.stats_pages(wrapped(out[:NB], NB))
def job(name):
    shuf = name.startswith("shuf:"); ws, _ = PL.load(name[5:] if shuf else name); ws = list(ws[:2 * PL.N])
    if shuf: random.Random(0).shuffle(ws)
    tr = [(P, be(ws, P, 0, 0)) for P in PL.GRID]; P, st = min(tr, key=lambda x: fit6(x[1]))
    H = [be(ws, P, s, PL.N) for s in (1, 2, 3)]; held = {k: float(np.mean([h[k] for h in H])) for k in K}
    return name, dict(best=P, held=held, held_in=ins(held))
if __name__ == "__main__":
    print("NB", NB, "REF_B", {k: round(v, 4) for k, v in REF.items()}, flush=True)
    langs = json.load(open(PL.D / "out_byear_sticky.json"))["langs"]; names = [x for k in langs for x in (k, "shuf:" + k)]; out = {}
    with ProcessPoolExecutor(2) as ex:
        for k, v in ex.map(job, names):
            out[k] = v; print(k, v["best"], len(v["held_in"]), sorted(set(K) - set(v["held_in"])), flush=True)
    import p3_ruler as P3; P3.setup(); ctl = {}
    for nm, kw in (("Gemini defaults", {}), ("Gemini best", dict(copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0))):
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42, **kw); s = [w for _, _, ls in sp for l in ls for w in l]; st = PL.stats_pages(wrapped(s[:NB], NB)); ctl[nm] = dict(st=st, inside=ins(st))
    st = PL.stats_pages(AP); ctl["VMS Currier A"] = dict(st=st, inside=ins(st))
    for k, v in ctl.items(): print("control", k, len(v["inside"]), sorted(set(K) - set(v["inside"])), flush=True)
    n = lambda k: len(out[k]["held_in"])
    lead = [k for k in langs if n(k) >= 7 and n("shuf:" + k) < 7]; leadp = [k for k in lead if "S2_zipf" in out[k]["held_in"]]
    summ = dict(lead=lead, lead_plus=leadp, S11u_in=sum("S11u" in out[k]["held_in"] for k in langs), S2_in=sum("S2_zipf" in out[k]["held_in"] for k in langs),
                above_twin=sum(n(k) > n("shuf:" + k) for k in langs), n=len(langs))
    print("SUMMARY", summ, flush=True)
    json.dump(dict(NB=NB, REF=REF, TOL=TOL, langs=langs, rows=out, controls=ctl, summary=summ), open(PL.D / "out_byear_curB.json", "w"), indent=1, default=float)
