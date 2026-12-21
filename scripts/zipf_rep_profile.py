"""Pre-registered + amended (NOTES 2026-11-25): frequency-band Zipf / local-repetition profile; by-ear languages (L) vs Gemini and G2x separately;
planted local copying (power, recovery), no-copy mixture gate (specificity) with fixed +-3-page fallback. VMS scored only after gates.
-> data/out_zipf_rep_profile.json. python -I."""
import sys, json, random, pathlib, collections
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import port_languages as PL, byear_sticky2 as B2
from heldout_pairs_v2 import wrapped
N = PL.N; C = (0, .05, .1, .2); KZ = ["Z_a", "Z_b", "Z_c"]; KR = ["R_top", "R_mid", "R_rare"]; KP = KZ + KR
LOCAL = "--local" in sys.argv
def slope(f, lo, hi):
    rk = np.arange(1, len(f) + 1); m = (rk >= lo) & (rk <= min(hi, len(f)))
    return float(np.polyfit(np.log(rk[m]), np.log(f[m]), 1)[0]) if m.sum() > 10 else float("nan")
def profile(pages, local=False):
    toks = [w for p in pages for l in p for w in l]; cnt = collections.Counter(toks); order = [w for w, _ in cnt.most_common()]
    rank = {w: i + 1 for i, w in enumerate(order)}; f = np.array([cnt[w] for w in order], float)
    out = dict(Z_a=slope(f, 5, 50), Z_b=slope(f, 51, 300), Z_c=slope(f, 301, 1000))
    band = lambda w: 0 if rank[w] <= 30 else (1 if rank[w] <= 300 else 2)
    near = np.zeros(3); far = np.zeros(3); tot = np.zeros(3); keys = [i for i, p in enumerate(pages) if len(p) > 3]
    for seed in (0, 1, 2):
        rng = random.Random(seed)
        for k in keys:
            ls = pages[k]; others = [o for o in keys if o != k and (not local or abs(o - k) <= 3)]
            for j in range(3, len(ls)):
                pn = set(w for l in ls[j - 3:j] for w in l); o = pages[rng.choice(others)]; st = rng.randrange(0, len(o) - 2); pf = set(w for l in o[st:st + 3] for w in l)
                for w in ls[j]: b = band(w); tot[b] += 1; near[b] += w in pn; far[b] += w in pf
    for b, nm in enumerate(KR): out[nm] = float((near[b] / tot[b]) / max(far[b] / tot[b], 1e-9))
    assert not any(np.isnan(v) for v in out.values()), out
    return out
def prof(stream): return profile(wrapped(stream[:N], N), LOCAL)
def plant(stream, c, seed):
    rng = random.Random(seed); out = []
    for w in stream: out.append(rng.choice(out[-50:]) if out and rng.random() < c else w)
    return out
def byear_stream(ws, P, seed, start):
    """sticky2 transform returning the token stream (same code path as byear_sticky2.sticky2)."""
    v, d, lam = P; r, rho, z = .05, .3, 3; rng = random.Random(seed); src = ws[start:start + N]; W = B2.VS.make_writer([src], lam); nw = [1 / (k + 1) for k in range(z)]; cur = {}; out = []
    for w in src:
        if rng.random() < r:
            out.append(f"#N{rng.choices(range(z), nw)[0]}")
            while rng.random() < rho: out.append(f"#N{rng.choices(range(z), nw)[0]}")
        if w not in cur: cur[w] = w
        if rng.random() < d: cur[w] = w if rng.random() >= v else rng.choice(W(w))
        out.append(cur[w])
    return out[:N]
def job_L(a):
    k, P = a; ws, _ = PL.load(k); ws = list(ws[:2 * N]); s0 = byear_stream(ws, P, 1, 0); s1 = byear_stream(ws, P, 1, N)
    return k, dict(h0={str(c): prof(plant(s0, c, 7) if c else s0) for c in C}, h1={str(c): prof(plant(s1, c, 7) if c else s1) for c in C}, s0=s0[:N // 2], s1=s1[:N // 2])
def gen_stream(name):
    if name.startswith("gemini"):
        import p3_ruler as P3; P3.setup(); kind, sd = name.split("|"); kw = {} if kind == "gemini_def" else dict(copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0)
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=int(sd), **kw); return [w for _, _, ls in sp for l in ls for w in l]
    import gen_crosspage as GC; return [w for pg in GC.G2x(int(name.split("|")[1])) for l in pg for w in l]
def job_G(name): return name, prof(gen_stream(name))
def job_mix(a): name, st = a; return name, prof(st)
def D(a, b, s, ks): return float(np.sqrt(np.mean([((a[k] - b[k]) / s[k]) ** 2 for k in ks])))
def loo(Lp, Gp, s):
    allp = [("L", p) for p in Lp] + [("G", p) for p in Gp]; acc = collections.Counter(); n = collections.Counter()
    v = lambda p: np.array([p[k] / s[k] for k in KR])
    for i, (fam, p) in enumerate(allp):
        rest = [x for j, x in enumerate(allp) if j != i]; cen = {f: np.mean([v(q) for ff, q in rest if ff == f], axis=0) for f in ("L", "G")}
        pred = min(cen, key=lambda f: np.linalg.norm(v(p) - cen[f])); n[fam] += 1; acc[fam] += pred == fam
    return {f: acc[f] / n[f] for f in n}
if __name__ == "__main__":
    X = json.load(open(PL.D / "out_byear_sticky2.json")); langs = X["langs"]; best = {k: tuple(X["rows"][k]["full"]["best"]) for k in langs}
    GN = {"Gemini": [f"gemini_def|{s}" for s in range(42, 47)] + [f"gemini_best|{s}" for s in range(42, 47)], "G2x": [f"G2x|{s}" for s in range(5)]}
    with ProcessPoolExecutor(2) as ex:
        L = dict(ex.map(job_L, [(k, best[k]) for k in langs])); G = dict(ex.map(job_G, [g for v in GN.values() for g in v]))
        pairs = list(zip(langs[0::2], langs[1::2]))
        MX = dict(ex.map(job_mix, [(f"{a}+{b}", L[a]["s1"] + L[b]["s1"]) for a, b in pairs]))
    base = {k: L[k]["h1"]["0"] for k in langs}
    s = {k: float(1.4826 * np.median(np.abs(np.array([base[x][k] for x in langs]) - np.median([base[x][k] for x in langs])))) for k in KP}
    FR = float(np.percentile([D(L[k]["h0"]["0"], base[k], s, KR) for k in langs], 90))
    pw = {str(c): float(np.mean([D(L[k]["h1"][str(c)], base[k], s, KR) > FR for k in langs])) for c in C[1:]}
    rr = [float(np.mean([L[k]["h1"][str(c)]["R_rare"] for k in langs])) for c in C]
    rec = {str(c): float(np.mean([min(C, key=lambda x: D(L[k]["h1"][str(c)], L[k]["h0"][str(x)], s, KR)) == c for k in langs])) for c in C}
    gateP = pw["0.1"] >= 0.8 and all(a < b for a, b in zip(rr, rr[1:]))
    mixd = {f"{a}+{b}": D(MX[f"{a}+{b}"], {k: (base[a][k] + base[b][k]) / 2 for k in KR}, s, KR) for a, b in pairs}
    gateN = float(np.mean([v <= FR for v in mixd.values()])) >= 0.8
    sep = {g: loo(list(base.values()), [G[x] for x in GN[g]], s) for g in GN}; gateS = all(all(v >= 0.9 for v in a.values()) for a in sep.values())
    out = dict(local=LOCAL, s=s, floor_R=FR, power=pw, recovery=rec, R_rare_by_c=rr, gateP=gateP, mix_D=mixd, gateN=gateN, sep=sep, gateS=gateS,
               L={k: dict(h0=v["h0"], h1=v["h1"]) for k, v in L.items()}, G=G)
    print("local", LOCAL, "| floor_R", round(FR, 3), "power", pw, "recovery", rec, "R_rare by c", [round(x, 3) for x in rr], "gateP", gateP, flush=True)
    print("gateN", gateN, "frac within", round(float(np.mean([v <= FR for v in mixd.values()])), 2), "| sep", sep, "gateS", gateS, flush=True)
    print("medians L", {k: round(float(np.median([base[x][k] for x in langs])), 3) for k in KP}, flush=True)
    for g in GN: print("medians", g, {k: round(float(np.median([G[x][k] for x in GN[g]])), 3) for k in KP}, flush=True)
    if gateP and gateS and gateN:
        from ivtff_parser import RAW_DIR, parse_ivtff
        import genre_wordorder as GW
        ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
        zpages = [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL]; zs = [w for p in zpages for l in p for w in l]
        cnt = collections.Counter(zs); ks = list(cnt); iid = random.Random(0).choices(ks, weights=[cnt[k] for k in ks], k=2 * N)
        own = [w for k in sorted(GW.OWN) for l in GW.OWN[k] for w in l]
        vms = {"VMS ZL (re-wrapped, primary)": prof(zs), "VMS ZL (real pages, secondary)": profile(zpages, LOCAL), "VMS own OCR (re-wrapped)": prof(own)}
        iidp = {str(c): prof(plant(iid, c, 7) if c else iid) for c in C}
        cen = {"L": {k: float(np.mean([q[k] for q in base.values()])) for k in KP}, **{g: {k: float(np.mean([G[x][k] for x in GN[g]])) for k in KP} for g in GN}}
        grp = {"L": list(base.values()), **{g: [G[x] for x in GN[g]] for g in GN}}; res = {}
        for vn, vp in vms.items():
            dR = {f: D(vp, cen[f], s, KR) for f in cen}; dZ = {f: D(vp, cen[f], s, KZ) for f in cen}
            inr = {f: {k: bool(min(q[k] for q in grp[f]) <= vp[k] <= max(q[k] for q in grp[f])) for k in KP} for f in grp}
            bc = [min(C, key=lambda c: D(L[k]["h1"][str(c)], vp, s, KR)) for k in langs]
            within = [k for k in langs if min(D(L[k]["h1"][str(c)], vp, s, KR) for c in C) <= FR]
            ic = min(C, key=lambda c: D(iidp[str(c)], vp, s, KR))
            outside_all = [k for k in KR if not any(inr[f][k] for f in grp)]
            res[vn] = dict(profile=vp, dR=dR, dZ=dZ, nearest_R=min(dR, key=dR.get), in_range=inr, best_c_median=float(np.median(bc)), best_c=dict(zip(langs, bc)),
                           within_floor_R=within, iid_best_c=ic, iid_dR={c: D(iidp[c], vp, s, KR) for c in iidp}, outside_all_R=outside_all)
            print(vn, {k: round(v, 3) for k, v in vp.items()}, "| dR", {f: round(x, 2) for f, x in dR.items()}, "dZ", {f: round(x, 2) for f, x in dZ.items()},
                  "| median best c", np.median(bc), "| within F_R", len(within), "| iid best c", ic, "| outside all on R", outside_all, flush=True)
        out["vms"] = res; out["iid_planted"] = iidp
    else:
        print("GATES FAILED - VMS NOT SCORED", flush=True)
    json.dump(out, open(PL.D / ("out_zipf_rep_profile" + ("_local" if LOCAL else "") + ".json"), "w"), indent=1, default=float)
