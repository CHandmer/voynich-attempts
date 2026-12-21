"""Pre-registered (NOTES 2026-11-25): by-ear vs Currier B v2. Like-for-like (re-wrapped) reference, measured tolerance (whole-text recipe on B),
all 8 stats fitted (S2 included), all 240 eligible rows, power gate before scoring, twins for >=7/8 rows. -> data/out_byear_curB2.json. python -I."""
import sys, json, random, pathlib, itertools
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent), str(pathlib.Path(__file__).resolve().parents[1])]
import port_languages as PL, variant_spelling as VS, key_invariant as KI
from heldout_pairs_v2 import wrapped, excess
from ivtff_parser import RAW_DIR, parse_ivtff
K = PL.KEYS; INV = K[2:]
GRID = list(itertools.product((0, .05, .1, .2, .35, .5), (2, 3), (0, .05), (0, .3)))
ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
flat = lambda fs: [w for f in fs for l in f.loci if l.locus_type == "P" and l.words for w in l.words]
BF = [f for f in ZL if f.meta.get("L") == "B"]; AF = [f for f in ZL if f.meta.get("L") == "A"]
BS = flat(BF); NB = len(BS)
def S(stream, n=None): n = n or len(stream); return PL.stats_pages(wrapped(stream[:n], n))
REF = S(BS); EVs, ODs = S(flat(BF[::2])), S(flat(BF[1::2])); EX = excess(wrapped(BS, NB))
FL = {"S2_zipf": "S2_zipf", "S3_hapax": "S3_hapax", "S9_top50_mi": "S9_top50_mi", "S10_redup": "S10_redup", "S11u": "S11_local_repeat", "S12u": "S12_sameline_ratio"}
TOL = {k: max(KI.TOL[FL[k]], abs(EVs[k] - ODs[k])) for k in INV}; TOL.update({k: 3 * EX[k + "_sd"] for k in ("XC", "XW")})
def ins(st): return [k for k in K if abs(st[k] - REF[k]) <= TOL[k]]
def fit8(st): return sum(min(abs(st[k] - REF[k]) / TOL[k], 5) for k in K)
def be(words, P, seed, start):
    v, lam, r, rho = P; z = 3; rng = random.Random(seed); src = words[start:start + NB]; W = VS.make_writer([src], lam); nw = [1 / (k + 1) for k in range(z)]; out = []
    for w in src:
        if rng.random() < r:
            out.append(f"#N{rng.choices(range(z), nw)[0]}")
            while rng.random() < rho: out.append(f"#N{rng.choices(range(z), nw)[0]}")
        out.append(rng.choice(W(w)) if v and rng.random() < v else w)
    return PL.stats_pages(wrapped(out[:NB], NB))
def words_of(name):
    shuf = name.startswith("shuf:"); ws, _ = PL.load(name[5:] if shuf else name); ws = list(ws[:2 * PL.N])
    if shuf: random.Random(0).shuffle(ws)
    return ws
def job_noise(name):
    ws = words_of(name); a, b = S(ws, NB), S(ws[PL.N:], NB); return name, {k: (a[k] - b[k]) / np.sqrt(2) for k in K}
def job(name):
    ws = words_of(name); tr = [(P, be(ws, P, 0, 0)) for P in GRID]; P, st = min(tr, key=lambda x: fit8(x[1]))
    H = [be(ws, P, s, PL.N) for s in (1, 2, 3)]; held = {k: float(np.mean([h[k] for h in H])) for k in K}
    return name, dict(best=P, train_in=ins(st), held=held, held_in=ins(held))
if __name__ == "__main__":
    print("NB", NB, "REF_B2", {k: round(v, 4) for k, v in REF.items()}, "\nTOL_B2", {k: round(v, 4) for k, v in TOL.items()}, flush=True)
    O = json.load(open(PL.OUT)); rows = sorted(k for k, v in O["byear"].items() if v)
    with ProcessPoolExecutor(2) as ex: NZ = dict(ex.map(job_noise, rows))
    cnt = lambda e: [k for k in K if abs(e[k]) <= TOL[k]]
    power = float(np.mean([len(cnt(e)) >= 7 for e in NZ.values()])); powerp = float(np.mean([len(cnt(e)) >= 7 and "S2_zipf" in cnt(e) for e in NZ.values()]))
    gate = powerp >= 0.8; print(f"POWER {power:.3f} POWER+ {powerp:.3f} gate {gate} (n {len(NZ)})", flush=True)
    out = dict(NB=NB, REF=REF, TOL=TOL, even=EVs, odd=ODs, power=power, power_plus=powerp, gate=gate, noise=NZ)
    if gate:
        R = {}
        with ProcessPoolExecutor(2) as ex:
            for k, v in ex.map(job, rows): R[k] = v; print(k, v["best"], len(v["held_in"]), sorted(set(K) - set(v["held_in"])), flush=True)
            cand = [k for k in rows if len(R[k]["held_in"]) >= 7]
            for k, v in ex.map(job, ["shuf:" + k for k in cand]): R[k] = v; print(k, v["best"], len(v["held_in"]), flush=True)
        import p3_ruler as P3; P3.setup(); ctl = {"VMS Currier A": S(flat(AF))}
        for nm, kw in (("Gemini defaults", {}), ("Gemini best", dict(copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0))):
            sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42, **kw); ctl[nm] = S([w for _, _, ls in sp for l in ls for w in l], NB)
        ctl = {k: dict(st=v, inside=ins(v)) for k, v in ctl.items()}
        for k, v in ctl.items(): print("control", k, len(v["inside"]), sorted(set(K) - set(v["inside"])), flush=True)
        n = lambda k: len(R[k]["held_in"])
        lead = [k for k in cand if n("shuf:" + k) < 7]; leadp = [k for k in lead if "S2_zipf" in R[k]["held_in"]]
        s2 = [k for k in rows if "S2_zipf" in R[k]["held_in"]]
        summ = dict(lead=lead, lead_plus=leadp, n_S2_in=len(s2), S2_in_v=[R[k]["best"][0] for k in s2], n_rows=len(rows))
        print("SUMMARY", summ, flush=True); out.update(rows=R, controls=ctl, summary=summ)
    else: print("POWER GATE FAILED - TEST UNINFORMATIVE", flush=True)
    json.dump(out, open(PL.D / "out_byear_curB2.json", "w"), indent=1, default=float)
