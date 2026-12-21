"""Pre-registered (NOTES 2026-11-23): remove the continuation-line y/d+ch/sh convention from the VMS, add it to Gemini held-out output; re-read LP. -> data/out_q5_convention.json"""
import sys, json, random, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; G = "-gemini/collab/gemini"; sys.path[:0] = [G, str(R / "scripts"), str(R)]
from q5_scorecard import m12, KEYS, tolerances, real, rm
from line_start_checks import CLS
pre, ch = CLS["y/d+ch/sh"], CLS["ch/sh"]; gfree = lambda w: not any(g in w for g in "ktpf")
def pages_with_flags(fs):   # (id, sec, lines) plus per-line continuation flag
    out = []
    for f in fs:
        ls, fl = [], []
        for l in f.loci:
            if l.locus_type == "P" and l.words: ls.append(list(l.words)); fl.append(not l.is_para_start)
        out.append(((f.folio_id, f.section, ls), fl))
    return out
def strip(pf, which, seed):
    rng = random.Random(seed); pages = [(i, s, [list(l) for l in ls]) for (i, s, ls), _ in pf]
    targets = [(pi, li) for pi, ((_, _, ls), fl) in enumerate(pf) for li, l in enumerate(ls) if fl[li] and pre(l[0])]
    if which == "control":
        others = [(pi, li) for pi, ((_, _, ls), fl) in enumerate(pf) for li, l in enumerate(ls) if fl[li] and not pre(l[0]) and len(l[0]) >= 2]
        targets = rng.sample(others, len(targets))
    for pi, li in targets: pages[pi][2][li][0] = pages[pi][2][li][0][1:]
    return pages, len(targets)
def patch(pages, yd, seed):
    rng = random.Random(seed); out = []
    for i, s, ls in pages:
        nl = []
        for k, l in enumerate(ls):
            l = list(l)
            if k > 0 and l and ch(l[0]) and gfree(l[0]) and rng.random() < 0.6: l[0] = ("y" if rng.random() < yd else "d") + l[0]
            nl.append(l)
        out.append((i, s, nl))
    return out
def gem_pages(seed):
    import p3_ruler as P3
    if not hasattr(P3, "GEN"): P3.setup()
    sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF[1::2], P3.OBS, copy_prob=0.2, mutate_prob=0.72, lag1_exact_avoid=1.0, seed=seed); return sp
def job(a):
    kind, seed, yd = a
    if kind == "gem": p = gem_pages(seed); return kind, seed, m12(p), m12(patch(p, yd, seed))
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]; pf = pages_with_flags(ZL[1::2]); pg, n = strip(pf, kind, seed); return kind, seed, n, m12(pg)
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    firsts = [l.words[0] for f in ZL for l in f.loci if l.locus_type == "P" and l.words and not l.is_para_start and pre(l.words[0])]
    yd = sum(w[0] == "y" for w in firsts) / len(firsts); print("y share among prefix forms", round(yd, 3), flush=True)
    full, ev, od = m12(real(ZL)), m12(real(ZL[0::2])), m12(real(ZL[1::2])); tol = tolerances(full, ev, od)
    jobs = [("strip", 0, yd)] + [("control", s, yd) for s in range(5)] + [("gem", s, yd) for s in (42, 43, 44)]
    with ProcessPoolExecutor(6) as ex: res = list(ex.map(job, jobs))
    out = dict(yd=yd, odd=od, tol=tol, runs=[]); L3 = ("LP_P", "LP_S", "EDGE")
    print("VMS odd", {k: round(od[k], 4) for k in L3})
    for r in res:
        if r[0] in ("strip", "control"): out["runs"].append(dict(kind=r[0], seed=r[1], n=r[2], stats=r[3])); print(r[0], r[1], "n", r[2], {k: round(r[3][k], 4) for k in L3})
        else:
            ins = lambda st: [k for k in KEYS if abs(st[k] - od[k]) <= tol[k]]
            out["runs"].append(dict(kind="gem", seed=r[1], before=r[2], after=r[3], inside_before=ins(r[2]), inside_after=ins(r[3])))
            print("gem", r[1], "before", {k: round(r[2][k], 4) for k in L3}, len(ins(r[2])), "/12 | after", {k: round(r[3][k], 4) for k in L3}, len(ins(r[3])), "/12")
    s_lp = [r["stats"]["LP_P"] for r in out["runs"] if r["kind"] == "strip"][0]; c_lp = float(np.mean([r["stats"]["LP_P"] for r in out["runs"] if r["kind"] == "control"]))
    g_lp = float(np.mean([r["after"]["LP_P"] for r in out["runs"] if r["kind"] == "gem"]))
    drop = 1 - s_lp / od["LP_P"]
    out["reading"] = ("convention accounts for the gap" if s_lp <= 0.060 and c_lp >= 0.075 and g_lp >= od["LP_P"] - tol["LP_P"] else
                      "edge signal broader than this convention" if drop < 0.25 else "partial")
    out.update(strip_LP_P=s_lp, control_LP_P=c_lp, gem_after_LP_P=g_lp, strip_drop=drop); print({k: out[k] for k in ("strip_LP_P", "control_LP_P", "gem_after_LP_P", "strip_drop", "reading")})
    json.dump(out, open(R / "data/out_q5_convention.json", "w"), indent=1, default=float)
