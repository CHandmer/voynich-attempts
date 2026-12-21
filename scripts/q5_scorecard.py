"""Pre-registered (NOTES 2026-11-23): twelve-measure Q5 scorecard. Modes: 'gemini' (gate + sweep chosen on even, scored on odd), 'timm' (port seeds vs full VMS). -> data/out_q5_scorecard[_timm].json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
RULER = ["S2_zipf", "S3_hapax", "S9_top50_mi", "S10_redup", "S11u", "S12u", "LP_P", "LP_S", "delta_local"]; KEYS = RULER + ["XC", "R1", "EDGE"]
def m12(pages):
    """pages: list of (id, section, lines)."""
    import p3_ruler as P3, line_locate as LL
    from heldout_pairs_v2 import excess
    from self_follow_v2 import analyse
    from phase2_slots_retest import fit_mdl_slots, evaluate_mdl_slot_channels
    pages = [p for p in pages if p[2]]; out = P3.stats(pages)
    out["XC"] = excess([ls for _, _, ls in pages])["XC"]; out["R1"] = analyse(("x", [l for _, _, ls in pages for l in ls]))["lag1"]["overall"]["ratio"]
    sm = fit_mdl_slots([w for _, _, ls in pages for l in ls for w in l], max_affix=3, n_iter=8, seed=0)
    a = evaluate_mdl_slot_channels(pages, sm, seed=0)["I_P_linepos"]; t = evaluate_mdl_slot_channels(LL.trim(pages), sm, seed=0)["I_P_linepos"]; out["EDGE"] = 1 - t / a if a else None
    return out
def real(fs): return [(f.folio_id, f.section, [l.words for l in f.loci if l.locus_type == "P" and l.words]) for f in fs]
def gem(a):
    import p3_ruler as P3
    if not hasattr(P3, "GEN"): P3.setup()
    tmpl, cp, mp, la, seed = a; fs = P3.PF[0::2] if tmpl == "even" else P3.PF[1::2]
    sp, _ = P3.GEN.generate_workshop_manuscript(fs, P3.OBS, copy_prob=cp, mutate_prob=mp, lag1_exact_avoid=la, seed=seed); return a, m12(sp)
def rm(x): return x, m12(x)
def score(st, ref, tol): return sum(min(abs(st[k] - ref[k]) / tol[k], 5) for k in KEYS), [k for k in KEYS if abs(st[k] - ref[k]) <= tol[k]]
def tolerances(full, ev, od):
    t = json.load(open(R / "data/out_p3_ruler_v2.json"))["tol"]; tol = {k: t[k] for k in RULER}; tol["XC"] = 0.0219
    for k in ("R1", "EDGE"): tol[k] = max(2 * abs(ev[k] - od[k]), 0.05)
    return tol
if __name__ == "__main__":
    mode = sys.argv[1]
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    with ProcessPoolExecutor(3) as ex: full, ev, od = [r for _, r in ex.map(rm, [real(ZL), real(ZL[0::2]), real(ZL[1::2])])]
    tol = tolerances(full, ev, od); gate = all(abs(ev[k] - od[k]) <= 2 * tol[k] for k in KEYS)
    print("full", {k: round(full[k], 4) for k in KEYS}, "\neven", {k: round(ev[k], 4) for k in KEYS}, "\nodd ", {k: round(od[k], 4) for k in KEYS}, "\ntol ", {k: round(tol[k], 4) for k in KEYS}, "\nGATE", gate, flush=True)
    out = dict(full=full, even=ev, odd=od, tol=tol, gate=gate)
    if not gate: json.dump(out, open(R / f"data/out_q5_scorecard{'_timm' if mode == 'timm' else ''}.json", "w"), indent=1, default=float); sys.exit("scorecard void")
    if mode == "gemini":
        grid = [(cp, mp, la) for cp in (0.0, 0.2, 0.44, 0.65) for mp in (0.5, 0.72, 0.9) for la in (0.4, 1.0)]; sel = []
        with ProcessPoolExecutor(8) as ex:
            for a, st in ex.map(gem, [("even", *g, 7) for g in grid]):
                sc, ins = score(st, ev, tol); sel.append(dict(cfg=a[1:4], score=sc, inside_even=ins, stats=st)); print("even", a[1:4], f"{sc:.2f} {len(ins)}/12", flush=True)
            sel.sort(key=lambda r: r["score"]); test = []
            for r in sel[:3]:
                res = [x for _, x in ex.map(gem, [("odd", *r["cfg"], s) for s in (42, 43, 44)])]; m = {k: float(np.mean([x[k] for x in res])) for k in KEYS}
                sc, ins = score(m, od, tol); test.append(dict(cfg=r["cfg"], inside=ins, stats=m, per_seed=res))
                print(f"ODD {r['cfg']}: {len(ins)}/12 missing {[k for k in KEYS if k not in ins]}", {k: round(m[k], 4) for k in KEYS}, flush=True)
        out.update(sweep_even=sel, test_odd=test, passed=any(len(t["inside"]) == 12 for t in test)); print("PASS" if out["passed"] else "NO PASS")
        json.dump(out, open(R / "data/out_q5_scorecard.json", "w"), indent=1, default=float)
    if mode == "timm":
        D = R / "data/timm_port"; files = sorted(D.glob("*_35k.txt")); pg = {}
        for f in files:
            L = [l.split() for l in open(f) if not l.startswith("#") and l.strip()]; pg[f.stem] = [(f"p{i}", "x", L[i:i + 29]) for i in range(0, len(L), 29)]
        with ProcessPoolExecutor(8) as ex: res = dict(zip(pg, [r for _, r in ex.map(rm, list(pg.values()))]))
        out["runs"] = res; out["choosers"] = {}
        for sc in ("page", "position"):
            rs = [v for k, v in res.items() if k.startswith(sc)]; m = {k: float(np.mean([r[k] for r in rs])) for k in KEYS}; sd = {k: float(np.std([r[k] for r in rs])) for k in KEYS}
            sc_, ins = score(m, full, tol); out["choosers"][sc] = dict(mean=m, sd=sd, inside=ins, n_seeds=len(rs))
            print(f"TIMM {sc} ({len(rs)} seeds): {len(ins)}/12 missing {[k for k in KEYS if k not in ins]}", {k: f"{m[k]:.4f}±{sd[k]:.4f}" for k in KEYS}, flush=True)
            for k, r in res.items():
                if k.startswith(sc): print("   ", k, f"{len(score(r, full, tol)[1])}/12")
        out["passed"] = any(len(v["inside"]) == 12 for v in out["choosers"].values()); print("PASS" if out["passed"] else "NO PASS")
        json.dump(out, open(R / "data/out_q5_scorecard_timm.json", "w"), indent=1, default=float)
