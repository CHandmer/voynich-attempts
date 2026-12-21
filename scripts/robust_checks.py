"""Pre-registered (NOTES 2026-11-22): (1) per-dialect references with page-bootstrap tolerances; (2) G12/G13 on battery_inv;
(3) cipher line length in chunked modes, with re-laid sub-lines. -> data/out_robust_checks.json"""
import sys, json, glob, random, pathlib, collections, ast
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import key_invariant as KI, genre_wordorder as GW, invariant_recheck as IR, bible_families as BF
from genre_wordorder import OWN
def fmt(st, ok=None): return " ".join((f"{st[k]:7.3f}" + ("" if ok is None or k in ok else "*"))[:8].rjust(8) for k in INVU)
# ---------------------------------------------------------------- (1) dialects
def dialects():
    pg = {k: [w for l in v for w in l] for k, v in OWN.items() if sum(map(len, v)) >= 50}
    feats = [f for f, _ in collections.Counter(w[-2:] for ws in pg.values() for w in ws).most_common(40)]
    keys = sorted(pg); X = np.array([[collections.Counter(w[-2:] for w in pg[k])[f] / len(pg[k]) for f in feats] for k in keys])
    best = None
    for s in range(10):
        rng = np.random.default_rng(s); C = X[rng.choice(len(X), 2, replace=False)]
        for _ in range(100):
            lab = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1); C2 = np.array([X[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(2)])
            if np.allclose(C2, C): break
            C = C2
        inert = ((X - C[lab]) ** 2).sum()
        if best is None or inert < best[0]: best = (inert, lab)
    lab = best[1]; dy = [np.mean([pg[k][i].endswith("dy") for k in np.array(keys)[lab == j] for i in range(len(pg[k]))]) for j in range(2)]
    bj = int(np.argmax(dy)); return {"A": {k: OWN[k] for k, l in zip(keys, lab) if l != bj}, "B": {k: OWN[k] for k, l in zip(keys, lab) if l == bj}}
def boot(pages, ntok, seed):
    rng = random.Random(seed); keys = list(pages); out, n, i = {}, 0, 0
    while n < ntok:
        k = rng.choice(keys); out[f"b{i}"] = pages[k]; n += sum(map(len, pages[k])); i += 1
    return battery_inv(out, seed=seed)
def bootjob(a): pages, ntok, s = a; return boot(pages, ntok, s)
# ---------------------------------------------------------------- (3) line length
def relay(L):
    out, j = [], 0
    for l in L:
        i = 0
        while i < len(l): n = GW.LL[j % len(GW.LL)]; out.append(l[i:i + n]); i += n; j += 1
    return out
def linecheck(a):
    name, lines, P, top = a
    import v4lite as V
    L, end = V.encipher(lines, P, 0, top); mean_len = float(np.mean([len(l) for l in L]))
    res = dict(text=name, P=list(P), tokens_per_line=mean_len, vms_tokens_per_line=float(np.mean(GW.LL)))
    for tag, f in (("as_is", lambda x: x), ("relaid", relay)):
        S = []
        for sd in (1, 2, 3):
            H, _ = V.encipher(lines, P, sd, top, start=end); S.append(battery_inv(KI.paginate(f(H)), seed=sd))
        st = {k: float(np.mean([x[k] for x in S])) for k in INVU}; s, ok = V.score(st); res[tag] = dict(stats=st, inside=ok)
    return res
if __name__ == "__main__":
    OUT = {}
    # (1)
    DL = dialects(); print("dialect pages A", len(DL["A"]), "B", len(DL["B"]), flush=True)
    jobs0 = IR.build_jobs()
    for dname, pages in DL.items():
        ntok = sum(len(l) for v in pages.values() for l in v); ref = battery_inv(pages)
        with ProcessPoolExecutor(8) as ex: B = list(ex.map(bootjob, [(pages, ntok, s) for s in range(100)]))
        tol = {k: 2 * float(np.nanstd([b[k] for b in B])) for k in INVU}
        IR.N = ntok
        with ProcessPoolExecutor(8) as ex:
            bj = [b for b in ex.map(IR.bible, sorted(glob.glob(str(BF.RAW / "*.xml")))) if b]
            out = list(ex.map(IR.job, jobs0 + bj))
        res = {}
        for name, n, st in out:
            if n < 0.9 * ntok: continue
            ok = [k for k in INVU if abs(st[k] - ref[k]) <= tol[k]]; res[name] = dict(tokens=n, stats=st, inside=ok, dist=sum(min(abs(st[k] - ref[k]) / max(tol[k], 1e-9), 5) for k in INVU))
        rk = sorted(res.items(), key=lambda x: (-len(x[1]["inside"]), x[1]["dist"]))
        print(f"\n== dialect {dname}: {len(pages)} pages, {ntok} tokens; {len(res)} texts scored")
        print(f"{'':46s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in INVU)); print(f"{'reference':46s} " + fmt(ref)); print(f"{'tolerance (2 SD page bootstrap)':46s} " + fmt(tol))
        for nm, r in rk[:12]: print(f"{nm[:46]:46s} " + fmt(r["stats"], r["inside"]) + f"  {len(r['inside'])}/6")
        print("score distribution:", sorted(collections.Counter(len(r["inside"]) for r in res.values()).items()), "| inside per stat:", {k: sum(k in r["inside"] for r in res.values()) for k in INVU}, flush=True)
        OUT[f"dialect_{dname}"] = dict(pages=sorted(pages), tokens=ntok, ref=ref, tol=tol, texts=res)
    # (2)
    import g12_model as G12, g13_model as G13, shuffle_c_variants as SV
    real = [(f, SV.sp(f), [l for l, _ in ls]) for f, ls in SV.pages.items()]
    zl_ref = battery_inv({f: ls for f, spl, ls in real if spl != "train"}); zl_tr = battery_inv({f: ls for f, spl, ls in real if spl == "train"})
    ztol = {k: max(OUT["dialect_A"]["tol"][k], OUT["dialect_B"]["tol"][k], abs(zl_ref[k] - zl_tr[k])) for k in INVU}
    a12 = list(map(float, json.load(open(D / "out_g12.json"))["chosen"].split(","))); a13 = list(map(float, json.load(open(D / "out_g13.json"))["chosen"].split(",")))
    print(f"\n== (2) generators vs ZL held-out pages (tolerance = max of dialect bootstrap tolerances and ZL train/held-out gap)")
    print(f"{'ZL held-out':30s} " + fmt(zl_ref)); print(f"{'tolerance':30s} " + fmt(ztol)); print(f"{'own OCR (all)':30s} " + fmt(battery_inv(OWN)))
    for nm, g in (("G12", lambda s: G12.gen(s, *a12)), ("G13", lambda s: G13.gen(s, *a13))):
        S = [battery_inv({f: ls for f, spl, ls in g(s) if spl != "train"}, seed=s) for s in range(3)]; st = {k: float(np.mean([x[k] for x in S])) for k in INVU}
        ok = [k for k in INVU if abs(st[k] - zl_ref[k]) <= ztol[k]]; OUT[nm] = dict(stats=st, inside=ok); print(f"{nm:30s} " + fmt(st, ok) + f"  {len(ok)}/6", flush=True)
    OUT["ZL_ref"] = zl_ref; OUT["ZL_tol"] = ztol
    # (3)
    import v4lite as V, verse_lines as VL, ga_scheme as GS, vedic_followup as VF
    v4 = json.load(open(D / "out_v4lite.json")); jobs = []
    src = {k: [l for l in (GS.clean(x) for x in VL.lines_of(p, 200000)) if len(l) >= 3] for k, p in VL.SRC.items()}
    for r in v4:
        ls = src[r["text"]]; top = [c for c, _ in collections.Counter(c for l in ls for w in l for c in w).most_common()]
        P = tuple(ast.literal_eval(r["best"]) if isinstance(r["best"], str) else r["best"]); jobs.append((r["text"], ls, P, top))
    vf = json.load(open(D / "out_vedic_followup.json")); P = tuple(ast.literal_eval(vf["best"]) if isinstance(vf["best"], str) else vf["best"])
    V.MODES = VF.V.MODES; jobs.append(("Rgveda (vedic best)", VF.RV, P, VF.TOP))
    with ProcessPoolExecutor(8) as ex: lc = list(ex.map(linecheck, jobs))
    print(f"\n== (3) cipher tokens per line (VMS {np.mean(GW.LL):.2f}) and held-out stats as laid vs re-laid into VMS-length sub-lines")
    for r in lc:
        print(f"{r['text'][:24]:24s} {str(tuple(r['P'])):26s} {r['tokens_per_line']:5.1f}/line  as-is {len(r['as_is']['inside'])}/6 S11u {r['as_is']['stats']['S11u']:.2f} S12u {r['as_is']['stats']['S12u']:.2f}"
              f"  | re-laid {len(r['relaid']['inside'])}/6 S11u {r['relaid']['stats']['S11u']:.2f} S12u {r['relaid']['stats']['S12u']:.2f} S10 {r['relaid']['stats']['S10_redup']:.4f} S9 {r['relaid']['stats']['S9_top50_mi']:.3f}")
    OUT["linecheck"] = lc
    json.dump(OUT, open(D / "out_robust_checks.json", "w"), indent=1, default=float)
