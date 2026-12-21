"""Pre-registered (NOTES 2026-11-23, P3 steps 1-3): nine-statistic ruler on ZL (six INVU + LP_P, LP_S, delta_local), its gate, Gemini's generator on it,
and a sweep of the generator's constants chosen on even folios and tested on odd folios. -> data/out_p3_ruler.json"""
import sys, json, random, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(G)]
R = pathlib.Path(__file__).resolve().parents[2]; sys.path += [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
KEYS = list(INVU) + ["LP_P", "LP_S", "delta_local"]
def setup():
    global ZL, PF, OBS, ALPHA, GEN
    from ivtff_parser import RAW_DIR, parse_ivtff
    from phase21_final_workshop_benchmark import WorkshopCribGenerator, extract_obstacle_flags_per_folio
    ZL = parse_ivtff(RAW_DIR / "ZL3b-n.txt"); PF = [f for f in ZL if f.paragraph_words()]; OBS = extract_obstacle_flags_per_folio(RAW_DIR / "ZL3b-n.txt")
    ALPHA = sorted(set("".join(w for f in PF for w in f.paragraph_words()))); GEN = WorkshopCribGenerator(ALPHA, k_tri=250, k_bi=80); GEN.fit(PF[::2])
def lines_of(f): return [l.words for l in f.loci if l.locus_type == "P" and l.words]
def stats(pages, seed=0):
    """pages: list of (folio_id, section, lines)."""
    from phase1_fingerprint import order_damage_word_level
    from phase2_slots_retest import fit_mdl_slots, evaluate_mdl_slot_channels
    b = battery_inv({p[0]: p[2] for p in pages}, seed=seed); out = {k: float(b[k]) for k in INVU}
    words = [w for _, _, ls in pages for l in ls for w in l]
    smap = fit_mdl_slots(words, max_affix=3, n_iter=8, seed=seed); sc = evaluate_mdl_slot_channels(pages, smap, seed=seed)
    out["LP_P"] = float(sc["I_P_linepos"]); out["LP_S"] = float(sc["I_S_linepos"])
    out["delta_local"] = float(order_damage_word_level(words[:25000], block_size=250, n_shuffles=4, seed=seed)["delta_local"]); return out
def real(fs): return [(f.folio_id, f.section, lines_of(f)) for f in fs]
def gen(a):
    tmpl, cp, mp, la, seed = a
    if "GEN" not in globals(): setup()
    fs = PF[0::2] if tmpl == "even" else PF[1::2] if tmpl == "odd" else PF
    sp, _ = GEN.generate_workshop_manuscript(fs, OBS, copy_prob=cp, mutate_prob=mp, lag1_exact_avoid=la, seed=seed)
    return a, stats(sp, seed)
def score(st, ref, tol): return sum(min(abs(st[k] - ref[k]) / tol[k], 5) for k in KEYS), [k for k in KEYS if abs(st[k] - ref[k]) <= tol[k]]
if __name__ == "__main__":
    setup(); full = stats(real(PF)); A = stats(real([f for i, f in enumerate(PF) if i % 4 in (0, 1)])); B = stats(real([f for i, f in enumerate(PF) if i % 4 in (2, 3)]))
    ev = stats(real(PF[0::2])); od = stats(real(PF[1::2]))
    inv = json.load(open(R / "data/out_invariant_recheck.json"))["tol"]; V2 = len(sys.argv) > 1 and sys.argv[1] == "v2"
    if V2:                                    # v2: 3 x SD of random 50% folio subsets about the full value
        rs = random.Random(0); n = len(PF); subs = []
        while len(subs) < 20:
            idx = sorted(rs.sample(range(n), n // 2))
            if idx not in (list(range(0, n, 2)), list(range(1, n, 2))): subs.append(idx)
        with ProcessPoolExecutor(8) as ex0: hs = list(ex0.map(stats, [real([PF[i] for i in ix]) for ix in subs]))
        sd = {k: float(np.sqrt(np.mean([(h[k] - full[k]) ** 2 for h in hs]))) for k in KEYS}; tol = {k: max(inv.get(k, 0.0), 3 * sd[k]) for k in KEYS}
    else: tol = {k: max(inv.get(k, 0.0), abs(A[k] - B[k])) for k in KEYS}
    rng = random.Random(0); shuf = [(p, s, [rng.sample(l, len(l)) for l in ls]) for p, s, ls in real(PF)]; sh = stats(shuf)
    g1 = all(abs(ev[k] - od[k]) <= (2 if V2 else 1) * tol[k] for k in KEYS); g2 = any(abs(sh[k] - full[k]) > tol[k] for k in ("S9_top50_mi", "LP_P", "LP_S"))
    print("full", {k: round(v, 4) for k, v in full.items()}); print("tol ", {k: round(v, 4) for k, v in tol.items()})
    print("even-odd gaps", {k: round(abs(ev[k] - od[k]), 4) for k in KEYS}, "-> halves agree:", g1); print("shuffle", {k: round(v, 4) for k, v in sh.items()}, "-> shuffle fails:", g2, flush=True)
    out = dict(full=full, even=ev, odd=od, tol=tol, shuffle=sh, gate=dict(halves_agree=g1, shuffle_fails=g2))
    if not (g1 and g2):
        print("RULER VOID"); json.dump(out, open(R / f"data/out_p3_ruler{'_v2' if V2 else ''}.json", "w"), indent=1); sys.exit()
    with ProcessPoolExecutor(8, initializer=setup) as ex:
        dflt = list(ex.map(gen, [("all", 0.44, 0.72, 0.40, s) for s in (42, 43, 44)]))
        dm = {k: float(np.mean([d[1][k] for d in dflt])) for k in KEYS}; sc, ins = score(dm, full, tol); out["default_even_fit"] = dict(stats=dm, score=sc, inside=ins)
        print(f"\nGemini default (tables on even folios), all folios: {len(ins)}/9 inside, missing {[k for k in KEYS if k not in ins]}", {k: round(v, 4) for k, v in dm.items()}, flush=True)
        grid = [(cp, mp, la) for cp in (0.0, 0.2, 0.44, 0.65) for mp in (0.5, 0.72, 0.9) for la in (0.4, 1.0)]
        sel = []
        for a, st in ex.map(gen, [("even", cp, mp, la, 7) for cp, mp, la in grid]):
            sc, ins = score(st, ev, tol); sel.append(dict(cfg=a[1:4], score=sc, inside_even=ins, stats=st)); print("even", a[1:4], f"score {sc:.2f} inside {len(ins)}/9", flush=True)
        sel.sort(key=lambda r: r["score"]); out["sweep_even"] = sel; test = []
        for r in sel[:3]:
            res = list(ex.map(gen, [("odd", *r["cfg"], s) for s in (42, 43, 44)])); m = {k: float(np.mean([x[1][k] for x in res])) for k in KEYS}
            sc, ins = score(m, od, tol); test.append(dict(cfg=r["cfg"], score=sc, inside=ins, stats=m))
            print(f"ODD {r['cfg']}: {len(ins)}/9 inside, missing {[k for k in KEYS if k not in ins]}", flush=True)
        out["test_odd"] = test; out["pass"] = any(len(t["inside"]) == 9 for t in test)
        abl = {cp: [s for s in sel if s["cfg"] == (cp, 0.72, 0.4)][0]["stats"] for cp in (0.0, 0.44)}; out["ablation_copy"] = abl
        print("\nablation copy 0 vs 0.44 (even folios):", {k: (round(abl[0.0][k], 4), round(abl[0.44][k], 4), round(ev[k], 4)) for k in ("LP_P", "LP_S", "delta_local", "S9_top50_mi", "S3_hapax", "S10_redup")})
        print("PASS" if out["pass"] else "NO PASS")
    json.dump(out, open(R / f"data/out_p3_ruler{'_v2' if V2 else ''}.json", "w"), indent=1, default=float)
