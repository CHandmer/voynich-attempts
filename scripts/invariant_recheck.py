"""Registered correction rerun (NOTES 2026-11-22): key-invariant statistics with S11u/S12u (no length filter), size-matched.
-> data/out_invariant_recheck.json"""
import sys, json, glob, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import key_invariant as KI, verse_lines as VL, multilang_stats as M, genre_wordorder as GW, bible_families as BF, recut_key as RK, noneu_invariant as NE
from genre_wordorder import OWN
N = sum(len(l) for v in OWN.values() for l in v)
KEYS = sorted(OWN); EV = {k: OWN[k] for k in KEYS[::2]}; OD = {k: OWN[k] for k in KEYS[1::2]}
def trunc(lines, n=None):
    n = N if n is None else n; out, c = [], 0
    for l in lines:
        if c + len(l) > n: l = l[:n - c]
        if l: out.append(l); c += len(l)
        if c >= n: break
    return out
def job(a):
    name, kind, L = a
    if kind == "lines": L = trunc(L); rs = [battery_inv(KI.paginate(L), seed=0)]; n = sum(map(len, L))
    else: L = trunc(L); rs = [battery_inv(GW.wrap(L, s), seed=s) for s in range(3)]; n = sum(map(len, L))
    return name, n, {k: float(np.nanmean([r[k] for r in rs])) for k in INVU}
def bible(f):
    lang = pathlib.Path(f).stem; its, n = [], 0
    try:
        for v in BF.verses(f):
            w = BF.words(lang, v)
            if w: its.append(w); n += len(w)
            if n >= N: break
    except Exception: return None
    return (f"[Bible] {lang}", "items", its) if n >= 30000 else None
def quintile_shuffle(pages, rng):
    out = {}
    for k, v in pages.items():
        pg = []
        for l in v:
            l = list(l); mid = l[1:-1]
            if len(mid) >= 5:
                bins = collections.defaultdict(list)
                for i, w in enumerate(mid): bins[int(5 * i / len(mid))].append(i)
                new = list(mid)
                for idx in bins.values():
                    ws = [mid[i] for i in idx]; rng.shuffle(ws)
                    for i, w in zip(idx, ws): new[i] = w
                l = [l[0]] + new + [l[-1]]
            pg.append(l)
        out[k] = pg
    return out
def interior_shuffle(pages, rng):
    out = {}
    for k, v in pages.items():
        out[k] = [[l[0]] + rng.sample(l[1:-1], len(l) - 2) + [l[-1]] if len(l) > 3 else list(l) for l in v]
    return out
def build_jobs():
    jobs = [(f"[verse] {k}", "lines", VL.lines_of(p, 40000)) for k, p in VL.SRC.items()]
    C = M.corpora(40000); jobs.append(("[prose] Latin herbal", "items", GW.items_of("lat", words=C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"], cap=40000)))
    rc = json.load(open(D / "out_recut_key.json"))[:10]; vsrc = dict((k, p) for k, p in VL.SRC.items())
    for r in rc:
        if r["text"] in vsrc: ls = VL.lines_of(vsrc[r["text"]], 40000)
        else:
            w = C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"]; ls, i, j = [], 0, 0
            while i < len(w): n = GW.LL[j % len(GW.LL)]; ls.append(w[i:i + n]); i += n; j += 1
        jobs.append((f"[recut] {r['text']} {r['set']}", "lines", [x for x in (RK.recut(l, set(r["letters"])) for l in ls) if x]))
    for name, kind, L in NE.sources():
        if sum(map(len, L)) >= 30000: jobs.append((f"[nonEU] {name}", kind, L))
    return jobs
if __name__ == "__main__":
    ref = battery_inv(OWN); ev, od = battery_inv(EV), battery_inv(OD)
    TOL = {k: max(KI.TOL.get(k, 0), abs(ev[k] - od[k])) for k in ("S2_zipf", "S3_hapax", "S9_top50_mi", "S10_redup")}
    TOL["S11u"] = max(KI.TOL["S11_local_repeat"], abs(ev["S11u"] - od["S11u"])); TOL["S12u"] = max(KI.TOL["S12_sameline_ratio"], abs(ev["S12u"] - od["S12u"]))
    jobs = build_jobs()
    with ProcessPoolExecutor(8) as ex:
        bj = [b for b in ex.map(bible, sorted(glob.glob(str(BF.RAW / "*.xml")))) if b]
        out = list(ex.map(job, jobs + bj))
    rng = random.Random(0)
    diag = {"real": ref, "interior_shuffle": battery_inv(interior_shuffle(OWN, rng)), "quintile_shuffle": battery_inv(quintile_shuffle(OWN, rng))}
    print(f"VMS tokens {N}; S9 real {diag['real']['S9_top50_mi']:.4f} / quintile-shuffle {diag['quintile_shuffle']['S9_top50_mi']:.4f} / interior-shuffle {diag['interior_shuffle']['S9_top50_mi']:.4f}")
    print(f"{'text':46s} {'tok':>6s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in INVU) + "  in")
    print(f"{'VMS all / even / odd':46s} {N:6d} " + " ".join(f"{ref[k]:7.3f}" for k in INVU)); print(f"{'':53s} " + " ".join(f"{ev[k]:7.3f}" for k in INVU)); print(f"{'':53s} " + " ".join(f"{od[k]:7.3f}" for k in INVU))
    print(f"{'tolerance':53s} " + " ".join(f"{TOL[k]:7.3f}" for k in INVU))
    res = {}
    for name, n, st in out:
        ok = [k for k in INVU if abs(st[k] - ref[k]) <= TOL[k]]; res[name] = dict(tokens=n, stats=st, inside=ok, dist=sum(min(abs(st[k] - ref[k]) / TOL[k], 5) for k in INVU))
    rk = sorted(res.items(), key=lambda x: (-len(x[1]["inside"]), x[1]["dist"]))
    for name, r in rk[:30]:
        st = r["stats"]; print(f"{name[:46]:46s} {r['tokens']:6d} " + " ".join((f"{st[k]:7.3f}" + ('' if k in r['inside'] else '*'))[:8].rjust(8) for k in INVU) + f"  {len(r['inside'])}/6")
    print("score distribution:", sorted(collections.Counter(len(r["inside"]) for r in res.values()).items()))
    print("inside per statistic:", {k: sum(k in r["inside"] for r in res.values()) for k in INVU}, "of", len(res))
    print("S12u > 1:", sorted([(n, round(r['stats']['S12u'], 3)) for n, r in res.items() if r['stats']['S12u'] > 1], key=lambda x: -x[1])[:15])
    json.dump(dict(ref=ref, even=ev, odd=od, tol=TOL, diag=diag, texts=res), open(D / "out_invariant_recheck.json", "w"), indent=1, default=float)
