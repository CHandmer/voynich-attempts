"""Pre-registered v2 (NOTES 2026-11-23): null-corrected held-out word-pair excess XC/XW; size check; Currier A/B effective-size and mixture controls; planted noise. -> data/out_heldout_pairs_v2.json"""
import sys, json, random, pathlib, difflib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path(__file__).resolve().parent; R = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(G)]; sys.path += [str(R / "scripts"), str(R)]
def lshuf(pages, seed):
    rng = random.Random(seed); return [[rng.sample(l, len(l)) for l in p] for p in pages]
def excess(pages):
    from pair_transfer import gain
    pages = [p for p in pages if p]; out = {}
    for V, k in (("C", "XC"), ("W", "XW")):
        tr = lambda ps: [l for p in ps[0::2] for l in p]
        g = gain(tr(pages), pages[1::2], V); nl = [gain(tr(q), q[1::2], V)["gain"] for q in (lshuf(pages, 1), lshuf(pages, 2))]
        out[k] = g["gain"] - float(np.mean(nl)); out[k + "_sd"] = (g["ci"][1] - g["ci"][0]) / 3.29; out[k + "_raw"] = g["gain"]; out[k + "_null"] = float(np.mean(nl))
    out["tokens"] = sum(len(l) for p in pages for l in p); return out
def wrapped(words, n):
    import genre_wordorder as GW
    return list(GW.wrap([list(words)[:n]], 0).values())
def job(a):
    tag, name, pages = a; return tag, name, excess(pages)
def corrupt(pages, p, seed=0):
    rng = random.Random(seed); c = [0]
    def f(w):
        if rng.random() < p: c[0] += 1; return f"hapax{c[0]}"
        return w
    return [[[f(w) for w in l] for l in pg] for pg in pages]
def disagreement(ZL):
    import genre_wordorder as GW
    pj = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}; zl = {f.folio_id: [l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL}
    tot = match = 0
    for k, ls in GW.OWN.items():
        fo = pj.get(int(k), {}).get("folios", [])
        if len(fo) != 1 or fo[0] not in zl: continue
        a = [w for l in zl[fo[0]] for w in l]; b = [w for l in ls for w in l]
        if not a or abs(len(a) - len(b)) > 0.3 * len(a): continue
        sm = difflib.SequenceMatcher(None, a, b, autojunk=False); match += sum(x.size for x in sm.get_matching_blocks()); tot += max(len(a), len(b))
    return 1 - match / tot, tot
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
    import genre_wordorder as GW, freq_align as F
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    P = lambda fs: [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in fs]
    zlp = P(ZL); own = [GW.OWN[k] for k in sorted(GW.OWN)]; Ap = P([f for f in ZL if f.meta.get("L") == "A"]); Bp = P([f for f in ZL if f.meta.get("L") == "B"])
    n = lambda ps: sum(len(l) for p in ps for l in p); NV, NA, NB = n(zlp), n(Ap), n(Bp)
    pdis, ntok = disagreement(ZL); print(f"ZL vs own OCR word disagreement {pdis:.3f} over {ntok} tokens; NV {NV} NA {NA} NB {NB}", flush=True)
    C = load_comparison_corpora(min_tokens=20000); hk = "med:lat_med_herbal"
    jobs = [("vms", "VMS ZL", zlp), ("vms", "VMS own OCR", own), ("vms", "VMS A", Ap), ("vms", "VMS B", Bp)]
    for k in C:
        for tag, N in (("full", NV), ("A", NA), ("B", NB)): jobs.append((tag, k, wrapped(C[k][1], N)))
    for N in (10000, 20000, 35000): jobs.append(("size", f"bible:Latin @{N}", wrapped(C["bible:Latin"][1], N)))
    jobs.append(("noise", f"Latin herbal, {pdis:.0%} words -> hapax", corrupt(wrapped(C[hk][1], NV), pdis)))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
    R_ = {(t, nm): r for t, nm, r in res}; V = R_[("vms", "VMS ZL")]; O = R_[("vms", "VMS own OCR")]
    tol = {k: max(3 * V[k + "_sd"], abs(V[k] - O[k])) for k in ("XC", "XW")}
    tolAB = {g: {k: 3 * R_[("vms", f"VMS {g}")][k + "_sd"] for k in ("XC", "XW")} for g in "AB"}
    ins = lambda r, ref, t: {k: abs(r[k] - ref[k]) <= t[k] for k in ("XC", "XW")}
    print("VMS", {nm: {k: round(R_[("vms", nm)][k], 4) for k in ("XC", "XW", "XC_raw", "XC_null", "XW_raw", "XW_null")} for nm in ("VMS ZL", "VMS own OCR", "VMS A", "VMS B")}, "\ntol", tol, "tolAB", tolAB, flush=True)
    # mixtures: A share from text1, B share from text2, interleaved by page
    full = sorted([(nm, r) for (t, nm), r in R_.items() if t == "full"], key=lambda kv: kv[1]["XW"])
    low3 = [nm for nm, _ in full[:3]]; mixes = [(a, b) for i, a in enumerate(low3) for b in low3[i + 1:]] + [(hk, "bible:Italian")]
    mj = []
    for a, b in mixes:
        pa, pb = wrapped(C[a][1], NA), wrapped(C[b][1], NB); mixed = []; ia = ib = 0; fa = len(pa) / (len(pa) + len(pb))
        while ia < len(pa) or ib < len(pb):
            if ib >= len(pb) or (ia < len(pa) and ia / max(len(pa), 1) <= ib / max(len(pb), 1)): mixed.append(pa[ia]); ia += 1
            else: mixed.append(pb[ib]); ib += 1
        mj.append(("mix", f"{a} (A share) + {b} (B share)", mixed))
    import p3_ruler as P3
    P3.setup()
    for nm, kw in (("Gemini generator (defaults)", {}), ("Gemini generator (best held-out setting)", dict(copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0))):
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42, **kw); mj.append(("gen", nm, [ls for _, _, ls in sp]))
    timm = [l.split() for l in open(R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    tp = [timm[i:i + 29] for i in range(0, len(timm), 29)]; NT = n(tp); mj.append(("timm", "Timm & Schinner shipped", tp))
    def trunc(ps, st, N):
        out, c = [], 0
        for p in ps[st:]:
            out.append(p); c += sum(map(len, p))
            if c >= N: break
        return out
    for i, st in enumerate((0, len(zlp) // 3, 2 * len(zlp) // 3)): mj.append(("vmswin", f"VMS window {i}", trunc(zlp, st, NT)))
    with ProcessPoolExecutor(8) as ex: res2 = list(ex.map(job, mj))
    for t, nm, r in res2: R_[(t, nm)] = r
    out = {"disagreement": pdis, "tol": tol, "tolAB": tolAB, "rows": [dict(tag=t, name=nm, **r) for (t, nm), r in R_.items()]}
    print(f"\n{'tag':5s} {'text':44s}    XC      XW   | in(full) | in(A-size vs VMS A) | in(B-size vs VMS B)")
    p1 = True
    for nm, r in full:
        a, b = R_[("A", nm)], R_[("B", nm)]; i0, iA, iB = ins(r, V, tol), ins(a, R_[("vms", "VMS A")], tolAB["A"]), ins(b, R_[("vms", "VMS B")], tolAB["B"])
        both = lambda d: d["XC"] and d["XW"]; p1 &= not (both(i0) or both(iA) or both(iB))
        print(f"full  {nm[:44]:44s} {r['XC']:+.4f} {r['XW']:+.4f} | {int(i0['XC'])}{int(i0['XW'])} | A {a['XC']:+.3f} {a['XW']:+.3f} {int(iA['XC'])}{int(iA['XW'])} | B {b['XC']:+.3f} {b['XW']:+.3f} {int(iB['XC'])}{int(iB['XW'])}")
    for (t, nm), r in R_.items():
        if t in ("mix", "gen", "size", "noise"):
            i0 = ins(r, V, tol); print(f"{t:5s} {nm[:60]:60s} {r['XC']:+.4f} {r['XW']:+.4f} | in {int(i0['XC'])}{int(i0['XW'])} (raw {r['XC_raw']:+.3f}/{r['XW_raw']:+.3f}, null {r['XC_null']:+.3f}/{r['XW_null']:+.3f})")
            if t == "mix": p1 &= not (i0["XC"] and i0["XW"])
    tw = [R_[("vmswin", f"VMS window {i}")] for i in range(3)]; T = R_[("timm", "Timm & Schinner shipped")]
    band = {k: [min(w[k] for w in tw) - tol[k], max(w[k] for w in tw) + tol[k]] for k in ("XC", "XW")}
    print("Timm", {k: round(T[k], 4) for k in ("XC", "XW")}, "VMS windows", [{k: round(w[k], 4) for k in ("XC", "XW")} for w in tw], "band", band)
    p3 = R_[("noise", f"Latin herbal, {pdis:.0%} words -> hapax")]["XW"] > V["XW"] + tol["XW"]
    out["predictions"] = dict(no_natural_or_mix_inside_both=bool(p1), noise_control_stays_above=bool(p3)); out["timm_band"] = band
    print("predictions", out["predictions"]); json.dump(out, open(R / "data/out_heldout_pairs_v2.json", "w"), indent=1, default=float)
