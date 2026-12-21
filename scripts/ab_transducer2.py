"""Registered 2026-12-04 (NOTES): A/B slot transducer v2. -> reports/ab_transducer2.json   usage: ab_transducer2.py [zl|own]"""
import sys, json, math, random, re, statistics as st, pathlib
from collections import Counter
from multiprocessing import Pool
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
SRC = sys.argv[1] if len(sys.argv) > 1 else "zl"
sys.argv = [sys.argv[0], SRC]
import ab_transducer as T
from zodiac_variants import units
def folio(f): return re.match(r"f(\d+)", f).group(1)
def tabs(S): return (S.PRE, S.SUF, S.CORE)
def freq_start(srcsplit, tgtsplit, S):
    out = []
    for k, L in enumerate(tabs(S)):
        def cnt(sp):
            c = Counter()
            for (p, cc, s), n in sp.items():
                if k == 0: c[p] += n
                elif k == 1: c[s] += n
                else:
                    for u in cc: c[u] += n
            return c
        cs, ct = cnt(srcsplit), cnt(tgtsplit)
        rs = sorted(L, key=lambda x: -cs[x]); rt = sorted(L, key=lambda x: -ct[x]); out.append(dict(zip(rs, rt)))
    return tuple(out)
def fit(src_words, tgt_train_words, S, V, seed):
    srcsplit = Counter(S.split(w) for w in src_words); tsplit = Counter(S.split(w) for w in tgt_train_words)
    tgt = Counter(S.join(*k) for k in tsplit.elements()) if False else Counter()
    for k, n in tsplit.items(): tgt[S.join(*k)] += n
    rng = random.Random(seed); best = None
    for r in range(6):
        if r == 0: tab = tuple({x: x for x in L} for L in tabs(S))
        elif r == 1: tab = freq_start(srcsplit, tsplit, S)
        else: tab = tuple(dict(zip(L, rng.sample(L, len(L)))) for L in tabs(S))
        tab = tuple(dict(t) for t in tab); cur = T.score(T.build(T.mapped(srcsplit, S, tab)), tgt, V)
        for sweep in range(3):
            entries = [(k, key) for k, L in enumerate(tabs(S)) for key in L]; rng.shuffle(entries)
            for k, key in entries:
                L = tabs(S)[k]; old = tab[k][key]; bv, bs = old, cur
                for v in L:
                    if v == old: continue
                    tab[k][key] = v; sc = T.score(T.build(T.mapped(srcsplit, S, tab)), tgt, V)
                    if sc < bs: bv, bs = v, sc
                tab[k][key] = bv; cur = bs
        if best is None or cur < best[0]: best = (cur, [dict(t) for t in tab])
    return best[1], best[0], srcsplit
def J(S, ws): return Counter(S.join(*S.split(w)) for w in ws)
def run(name, src, ttr, the, S, seed, eval_on=None):
    """fit src->ttr; score on the (if given) other held set eval_on (for the shape null), else on the."""
    V = len(S.CORE) + 2; tab, obj, sp = fit(src, ttr, S, V, seed); held = eval_on if eval_on is not None else the
    th = J(S, held); Hid = T.score(T.build(J(S, src)), th, V); Hmap = T.score(T.build(T.mapped(sp, S, tab)), th, V)
    r = dict(name=name, H_id=Hid, H_map=Hmap, delta=Hid - Hmap, train_obj=obj, changed=sum(a != b for t in tab for a, b in t.items()))
    print(f"{name:26s} Hid {Hid:6.3f} Hmap {Hmap:6.3f} delta {r['delta']:+.3f} changed {r['changed']}", flush=True); return r
def partial_key(S, k, rng):
    tab = tuple({x: x for x in L} for L in tabs(S)); ent = [(i, x) for i, L in enumerate(tabs(S)) for x in L]
    for _ in range(k):
        i = rng.randrange(3); a, b = rng.sample(tabs(S)[i], 2); tab[i][a], tab[i][b] = tab[i][b], tab[i][a]
    return tab
def respell(S, tab, ws): return ["".join(S.join(tab[0][p], tuple(tab[2].get(u, u) for u in c), tab[1][s])) for p, c, s in map(S.split, ws)]
def gap(S, src, ttr, the):
    V = len(S.CORE) + 2; th = J(S, the); return T.score(T.build(J(S, src)), th, V) - T.score(T.build(J(S, ttr)), th, V)
def calibrate(S, src, ttr, the, base_seed):
    for k in range(1, 40):
        gs = []
        for d in range(3):
            tab = partial_key(S, k, random.Random(base_seed + 1000 * k + d)); gs.append(gap(S, src, respell(S, tab, ttr), respell(S, tab, the)))
        if 2.5 <= st.median(gs) <= 3.5: return k
        if st.median(gs) > 3.5: return k
    return 39
def main():
    T.folio = folio; pg = T.vms_pages(); rng = random.Random(43)
    fB = sorted({folio(f) for L, f in pg if L == "B"}, key=int); fBt, fBh = set(fB[1::2]), set(fB[0::2])   # swapped vs v1
    Btr, Bhe = T.take(pg, "B", fBt), T.take(pg, "B", fBh); nB = len(Btr)
    fA = sorted({folio(f) for L, f in pg if L == "A"}, key=int); rng.shuffle(fA); Atr, used = [], set()
    for f in fA:
        if len(Atr) >= nB: break
        Atr += T.take(pg, "A", {f}); used.add(f)
    rest = sorted(set(fA) - used, key=int); Ah1, Ah2 = T.take(pg, "A", set(rest[0::2]))[:nB], T.take(pg, "A", set(rest[1::2]))
    print(f"[{SRC} v2] A-train {len(Atr)} B-train {nB} B-held {len(Bhe)} A-held {len(Ah1)}/{len(Ah2)}", flush=True)
    core = {u for ws in (Atr, Btr, Bhe, Ah1, Ah2) for w in ws for u in T.VSlots.split(w)[1]} | set(units("".join(T.VSlots.PRE[1:]) + "".join(T.VSlots.SUF[1:])))
    S = T.VSlots(core)
    import multilang_stats as M
    d = [w for w in M.norm_words(M.strip_gutenberg(open(M.D / "corpora/pg23306.txt", encoding="utf-8", errors="ignore").read())) if w.isalpha()]
    ita = [w for w in M.corpora(0)["Italian (Dante)"] if w.isalpha()]
    nA, nH = len(Atr), len(Bhe); LA = d[:nA]; LB = d[10000:10000 + nB + nH]; LB2 = d[15000:15000 + nB + nH]
    letters = sorted({ch for w in LA + LB + LB2 + ita[:nB + nH] for ch in w}); LS = T.LSlots(letters)
    kV = calibrate(S, Atr, Ah1, Ah2, 500); kL = calibrate(LS, LA, LB[:nB], LB[nB:], 600); print("calibrated swaps: VMS", kV, "Latin", kL, flush=True)
    jobs = [("VMS A->B", Atr, Btr, Bhe, S, 1, None), ("VMS B->A", Btr, Ah1, Ah2, S, 2, None)]
    Bt = sorted(set(Btr) | set(Bhe))
    for k in range(5):
        pm = dict(zip(Bt, random.Random(100 + k).sample(Bt, len(Bt)))); jobs.append((f"SHAPE B s{k}", Atr, [pm[w] for w in Btr], None, S, 10 + k, Bhe))
    for k in range(3):
        ff = list(fA); random.Random(200 + k).shuffle(ff); tr, u = [], set()
        for f in ff:
            if len(tr) >= nB: break
            tr += T.take(pg, "A", {f}); u.add(f)
        rr = sorted(set(fA) - u, key=int); jobs.append((f"C2 sameA s{k}", tr, T.take(pg, "A", set(rr[0::2]))[:nB], T.take(pg, "A", set(rr[1::2])), S, 20 + k, None))
    for k in range(3):
        tab = partial_key(S, kV, random.Random(300 + k)); ptr, phe = respell(S, tab, Ah1), respell(S, tab, Ah2)
        jobs.append((f"P1 VMSkey k{k}", Atr, ptr, phe, S, 30 + k, None))
        pt = sorted(set(ptr) | set(phe))
        for s in range(2):
            pm = dict(zip(pt, random.Random(700 + 10 * k + s).sample(pt, len(pt)))); jobs.append((f"P1 VMSkey k{k} SHAPE s{s}", Atr, [pm[w] for w in ptr], None, S, 60 + 10 * k + s, phe))
    for k in range(3):
        tab = partial_key(LS, kL, random.Random(400 + k)); jobs.append((f"P2 Latinkey k{k}", LA, respell(LS, tab, LB[:nB]), respell(LS, tab, LB[nB:]), LS, 40 + k, None))
    jobs.append(("L same Latin", LA, LB2[:nB], LB2[nB:], LS, 45, None))
    jobs.append(("P3 Latin->Italian", LA, ita[:nB], ita[nB:nB + nH], LS, 50, None))
    with Pool(2) as pool: res = pool.starmap(run, jobs)
    g = {r["name"]: r for r in res}
    # gaps / F
    V = len(S.CORE) + 2; VL = len(LS.CORE) + 2
    def selfH(S_, ttr, the): return T.score(T.build(J(S_, ttr)), J(S_, the), len(S_.CORE) + 2)
    for (name, src, ttr, the, S_, seed, ev) in jobs:
        if ev is None: g[name]["H_self"] = selfH(S_, ttr, the); g[name]["gap"] = g[name]["H_id"] - g[name]["H_self"]; g[name]["F"] = g[name]["delta"] / g[name]["gap"]
    sh = [g[f"SHAPE B s{k}"]["delta"] for k in range(5)]; c2g = [g[f"C2 sameA s{k}"]["gap"] for k in range(3)]
    v = g["VMS A->B"]; FP1 = [g[f"P1 VMSkey k{k}"]["F"] for k in range(3)]; FP2 = [g[f"P2 Latinkey k{k}"]["F"] for k in range(3)]
    V3 = sum(g[f"P1 VMSkey k{k}"]["delta"] >= max(g[f"P1 VMSkey k{k} SHAPE s{s}"]["delta"] for s in range(2)) + 0.3 for k in range(3))
    val = dict(V1=v["gap"] >= 0.3 and v["gap"] >= 3 * st.pstdev(c2g), V2=st.mean(FP1) >= 0.6 and st.mean(FP2) >= 0.6, V3=V3 >= 2,
               vms_gap=v["gap"], sdC2=st.pstdev(c2g), P1F=FP1, P2F=FP2, P1_gaps=[g[f"P1 VMSkey k{k}"]["gap"] for k in range(3)], V3_count=V3, kV=kV, kL=kL)
    if not (val["V1"] and val["V2"] and val["V3"]): verdict = "VOID"
    elif v["delta"] >= max(sh) + 0.3 and v["F"] >= 0.5 * st.mean(FP1): verdict = "Compact re-spelling beyond shape matching (key vs dialect vs scribe not separated); needs own-reading replication"
    elif v["delta"] <= max(sh): verdict = "Not beyond shape matching"
    else: verdict = "Undecided"
    out = dict(src=SRC, validity=val, shape_deltas=sh, verdict=verdict, results=list(g.values()))
    print("VALIDITY", val); print("VMS delta", round(v["delta"], 3), "F", round(v["F"], 3), "shape max", round(max(sh), 3)); print("VERDICT", verdict, flush=True)
    json.dump(out, open(R / f"reports/ab_transducer2{'' if SRC == 'zl' else '_' + SRC}.json", "w"), indent=1, default=str)
if __name__ == "__main__": main()
