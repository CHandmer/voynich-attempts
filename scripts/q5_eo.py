"""Pre-registered (NOTES 2026-11-24, conductor (b)): end->onset coupling (EO) as the 13th Q5 measure. Gate (even/odd), negative control (within-line
shuffle), planted positive control (coupling planted into Timm port output), then Timm (10 files, 3 noise levels) and Gemini (top-3 configs, odd folios).
-> data/out_q5_eo.json. python -I, 2 workers."""
import sys, json, random, pathlib, collections, glob
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import onset_mi_all as OM, q5_noise_real as QN
RHOS = [0.25, 0.5, 0.75, 1.0]
def ilfmt(pages): return [(a, b, [(l, False, "P") for l in ls]) for a, b, ls in pages]
def EO(pages): return OM.mi(ilfmt([p for p in pages if p[2]]))["MI"]
def zl():
    from ivtff_parser import RAW_DIR, parse_ivtff
    from q5_scorecard import real
    Z = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]; return real(Z), real(Z[0::2]), real(Z[1::2])
def timm(f):
    L = [l.split() for l in open(f) if not l.startswith("#") and l.strip()]; return [(f"p{i}", "x", L[i:i + 29]) for i in range(0, len(L), 29)]
def cond_onset(pages):
    C = collections.defaultdict(collections.Counter)
    for _, _, ls in pages:
        for l in ls:
            for a, b in zip(l, l[1:]): C[a[-1:]][b[:1]] += 1
    return C
def plant(pages, C, rho, seed):
    """With prob rho, a non-first word is replaced by a frequency-weighted word of the same text whose onset is drawn from the reference P(onset | prev end)."""
    rng = random.Random(seed); f = collections.Counter(w for _, _, ls in pages for l in ls for w in l); by = collections.defaultdict(list)
    for w, c in f.items(): by[w[:1]].append((w, c))
    out = []
    for a, b, ls in pages:
        nl = []
        for l in ls:
            l = list(l)
            for i in range(1, len(l)):
                if rng.random() < rho and C.get(l[i - 1][-1:]):
                    d = C[l[i - 1][-1:]]; o = rng.choices(list(d), list(d.values()))[0]
                    if by.get(o): l[i] = rng.choices([w for w, _ in by[o]], [c for _, c in by[o]])[0]
            nl.append(l)
        out.append((a, b, nl))
    return out
def shuf(pages, seed):
    rng = random.Random(seed); return [(a, b, [rng.sample(l, len(l)) for l in ls]) for a, b, ls in pages]
def gem(a):
    import p3_ruler as P3
    if not hasattr(P3, "GEN"): P3.setup()
    cp, mp, la, seed = a; sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF[1::2], P3.OBS, copy_prob=cp, mutate_prob=mp, lag1_exact_avoid=la, seed=seed); return a, EO(sp)
def job(a):
    kind = a[0]
    if kind == "timm": _, f, p = a; pg = timm(f); return a, EO(QN.noisy(pg, p, 1) if p else pg)
    if kind == "plant": _, f, rho, s, C = a; return a[:4], EO(plant(timm(f), C, rho, s))
    if kind == "gem": return a, gem(a[1:])[1]
CREF = None
if __name__ == "__main__":
    full, ev, od = zl()
    e_full, e_ev, e_od = EO(full), EO(ev), EO(od); e_noisy = EO(QN.noisy(full, 0.073, 1))
    tol = max(2 * abs(e_ev - e_od), abs(e_full - e_noisy), 0.02); gate = abs(e_ev - e_od) <= 2 * tol
    out = dict(full=e_full, even=e_ev, odd=e_od, noisy073=e_noisy, tol=tol, gate=gate); print(out, flush=True)
    neg = [EO(shuf(full, s)) for s in range(5)]; out["neg_shuffled"] = neg; neg_ok = all(abs(x - e_full) > tol for x in neg)
    CREF = cond_onset(full); files = sorted(glob.glob(str(D / "timm_port/page_seed*_35k.txt")))
    Cd = {k: dict(v) for k, v in CREF.items()}
    with ProcessPoolExecutor(2) as ex:
        P = dict(ex.map(job, [("plant", f, r, s, Cd) for f in files for r in RHOS for s in (0,)]))
    out["planted"] = {f"rho={r}": [P[("plant", f, r, 0)] for f in files] for r in RHOS}
    inside = {r: sum(abs(P[("plant", f, r, 0)] - e_full) <= tol for f in files) for r in RHOS}
    pos_ok = any(v >= 3 for v in inside.values()); out.update(neg_ok=neg_ok, planted_inside=inside, pos_ok=pos_ok)
    valid = gate and neg_ok and pos_ok; out["valid"] = valid
    print("neg", [round(x, 3) for x in neg], "planted", {k: [round(x, 3) for x in v] for k, v in out["planted"].items()}, "inside", inside, "VALID", valid, flush=True)
    if valid:
        allf = sorted(glob.glob(str(D / "timm_port/*_35k.txt"))); cfgs = [tuple(t["cfg"]) for t in json.load(open(D / "out_q5_scorecard.json"))["test_odd"]]
        with ProcessPoolExecutor(2) as ex: G = dict(ex.map(job, [("timm", f, p) for f in allf for p in (0, 0.037, 0.073)] + [("gem", *c, s) for c in cfgs for s in (42, 43, 44)]))
        T = {pathlib.Path(f).stem: {p: G[("timm", f, p)] for p in (0, 0.037, 0.073)} for f in allf}
        Gm = {str(c): [G[("gem", *c, s)] for s in (42, 43, 44)] for c in cfgs}
        out["timm"] = T; out["gemini_odd"] = Gm
        out["timm_pass"] = {sc: abs(np.mean([v[0] for k, v in T.items() if k.startswith(sc)]) - e_full) <= tol for sc in ("page", "position")}
        out["gemini_pass"] = {c: abs(np.mean(v) - e_od) <= tol for c, v in Gm.items()}
        print("timm", {k: {p: round(x, 3) for p, x in v.items()} for k, v in T.items()}, "\ngemini", Gm, "\npass", out["timm_pass"], out["gemini_pass"], flush=True)
    else: print("EO measure not valid: generators not scored")
    json.dump(out, open(D / "out_q5_eo.json", "w"), indent=1, default=str)
