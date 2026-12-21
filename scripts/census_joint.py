"""Registered 2026-12-03 (NOTES): joint generator test. Part A: existing generators' joint consistency on W1-W9b. Part B: fitted composite Dhab."""
import sys, json, random, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, core_syllable as CS
ROWS = ["W1", "W2", "W3", "W4", "W5", "W6", "W7", "W8", "W9", "W9b"]; FIT = ["W3", "W6", "W8"]; HELD = ["W1", "W2", "W4", "W5", "W7", "W9", "W9b"]
RES = json.load(open(R / "data/out_census.json"))["cells"]; VM = RES["VMS"]
def inside(e_list, rid, margin=None):
    m = 2 * VM[rid]["se"] if margin is None else margin; return min(e_list) - m <= VM[rid]["E"] <= max(e_list) + m
def partA():
    cl = collections.defaultdict(list)
    for k, v in RES.items():
        if ":" in k and all(r in v for r in ROWS): cl[k.split(":")[0]].append(v)
    out = {}
    for c, vs in cl.items():
        ok = {r: inside([v[r]["E"] for v in vs], r) for r in ROWS}; out[c] = dict(n=len(vs), consistent=[r for r in ROWS if ok[r]], k=sum(ok.values()))
        print(f"{c:9s} {out[c]['k']:2d}/10  {' '.join(out[c]['consistent'])}", flush=True)
    return out
V = None; P = dict(sp=0.0, ss=0.0, sj=0.0); JMODE = ["reject"]   # "feasible" = Dhab2 (registered 2026-12-03 after v1 diagnosis)
def setup():
    global V, D, C3, byc_p, byc_s, Tr, ks_core, ws_core
    V = C.vms_pages(); C.set_text_class("Dhab:0")
    toks = [w for p in V for l in p["lines"] for w in l] + [w for p in V for w in p["labels"]]
    d = [CS.dec(w) for w in toks]; C3 = [collections.Counter(x[j] for x in d) for j in range(3)]
    cl = lambda x: min(len(C.glyphs(x)) if x else 0, 2)
    byc_p = collections.defaultdict(list); byc_s = collections.defaultdict(list)
    for k in C3[0]: byc_p[cl(k)].append(k)
    for k in C3[2]: byc_s[cl(k)].append(k)
    ks_core = list(C3[1]); ws_core = [C3[1][k] for k in ks_core]
    Tr = collections.defaultdict(collections.Counter)
    for p in V:
        for l in p["lines"]:
            for a, b in zip(l, l[1:]): Tr[C.glyphs(a)[-1]][C.glyphs(b)[0]] += 1
def classw(byc, Cn): c = collections.Counter(); [c.__setitem__(k, sum(Cn[x] for x in v)) for k, v in byc.items()]; ks = sorted(c); return ks, [c[k] for k in ks]
def dhab(seed):
    rng = random.Random(seed); pk, pw = classw(byc_p, C3[0]); sk, sw = classw(byc_s, C3[2])
    def line(n):
        row, stp, sts, h = [], None, None, [None, None]
        for _ in range(n):
            stp = stp if (stp is not None and rng.random() < P["sp"]) else rng.choices(pk, pw)[0]
            sts = sts if (sts is not None and rng.random() < P["ss"]) else rng.choices(sk, sw)[0]
            tgt = None
            if row and rng.random() < P["sj"]:
                t = Tr.get(C.glyphs(row[-1])[-1])
                if t: tgt = rng.choices(list(t), list(t.values()))[0]
            spool = byc_s[sts]; sw_ = [C3[2][k] for k in spool]
            if JMODE[0] == "feasible" and tgt is not None:
                okc = [c for c in pk if any(C.glyphs(k)[0] == tgt for k in byc_p[c] if k)] + ([0] if any(k and C.glyphs(k)[0] == tgt for k in ks_core) and 0 in pk else [])
                okc = sorted(set(okc))
                if okc:
                    if stp not in okc: stp = rng.choices(okc, [pw[pk.index(c)] for c in okc])[0]
                    if stp == 0:
                        pre = ""; cc = [(k, x) for k, x in zip(ks_core, ws_core) if k and C.glyphs(k)[0] == tgt]
                        core = rng.choices([k for k, _ in cc], [x for _, x in cc])[0]
                    else:
                        pp = [(k, C3[0][k] * (0.8 if k == h[-1] else 1.1 if (k == h[-2] and h[-2] != h[-1]) else 1.0)) for k in byc_p[stp] if k and C.glyphs(k)[0] == tgt]
                        pre = rng.choices([k for k, _ in pp], [x for _, x in pp])[0]; core = rng.choices(ks_core, ws_core)[0]
                    wd = pre + core + rng.choices(spool, sw_)[0]; h.append(pre); row.append(wd); continue
            pool = byc_p[stp]; w = [C3[0][k] * (0.8 if k == h[-1] else 1.1 if (k == h[-2] and h[-2] != h[-1]) else 1.0) for k in pool]
            for _t in range(100):
                pre = rng.choices(pool, w)[0]; wd = pre + rng.choices(ks_core, ws_core)[0] + rng.choices(spool, sw_)[0]
                if not wd: continue
                if tgt is None or C.glyphs(wd)[0] == tgt: break
            h.append(pre); row.append(wd or "o")
        return row
    return [dict(lines=[line(len(l)) for l in p["lines"]], pstart=list(p["pstart"]), labels=line(len(p["labels"])), meta=dict(p["meta"])) for p in V]
ROW = {r["id"]: r for r in C.ROWS}
def ev(Pg, rid, seed, k=None):
    rng = random.Random(seed); return C.summarise(C.terms(ROW[rid], Pg, rng, k or C.K))["E"]
def rpre(Pg, seed):
    rng = random.Random(seed); pre = lambda w: CS.dec(w)[0]
    def rate(Q): return np.mean([pre(a) == pre(b) for p in Q for l in p["lines"] for a, b in zip(l, l[1:])])
    return float(rate(Pg) / np.mean([rate(C.n_line(Pg, rng)) for _ in range(5)]))
def fitval(rids):
    texts = [dhab(sd) for sd in (901, 902)]; return {r: float(np.mean([ev(t, r, sd, 5) for t, sd in zip(texts, (901, 902))])) for r in rids}
def grid1(key, vals, rid):
    best = None
    for v in vals:
        P[key] = v; e = fitval([rid])[rid]; d = abs(e - VM[rid]["E"]); print(f"  {key}={v:.2f} {rid} {e:.4f} (VMS {VM[rid]['E']:.4f})", flush=True)
        if best is None or d < best[0]: best = (d, v)
    P[key] = best[1]; return best[1]
def partB():
    setup(); log = {}
    log["sj"] = grid1("sj", [round(0.1 * i, 2) for i in range(10)], "W3")
    log["sp"] = grid1("sp", [round(0.05 * i, 2) for i in range(9)], "W6")
    log["ss"] = grid1("ss", [round(0.05 * i, 2) for i in range(9)], "W8")
    c0 = dict(P); best = None
    for dj in (-0.1, 0, 0.1):
        for dp in (-0.05, 0, 0.05):
            for ds in (-0.05, 0, 0.05):
                P.update(sj=min(max(c0["sj"] + dj, 0), 1), sp=max(c0["sp"] + dp, 0), ss=max(c0["ss"] + ds, 0))
                f = fitval(FIT); sc = sum(((f[r] - VM[r]["E"]) / VM[r]["se"]) ** 2 for r in FIT); print("  joint", dict(P), {r: round(f[r], 4) for r in FIT}, round(sc, 2), flush=True)
                if best is None or sc < best[0]: best = (sc, dict(P))
    P.update(best[1]); log["final"] = dict(P); print("FINAL", P, flush=True)
    ev_ = {r: [] for r in ROWS}; rp = []
    for sd in range(301, 306):
        t = dhab(sd)
        for r in ROWS: ev_[r].append(ev(t, r, sd))
        rp.append(rpre(t, sd)); print("seed", sd, {r: round(ev_[r][-1], 4) for r in ROWS}, "Rpre", round(rp[-1], 3), flush=True)
    C.set_text_class("VMS"); rv = rpre(V, 1)
    fit_ok = {r: inside(ev_[r], r) for r in FIT}; held = {r: inside(ev_[r], r) for r in HELD}; held["Rpre"] = min(rp) - 0.02 <= rv <= max(rp) + 0.02
    k = sum(held.values()); reached = all(fit_ok.values())
    verdict = ("located: three independent edge habits" if k >= 6 else "not located: edge habits miss " + ",".join(r for r, v in held.items() if not v)) if reached else "fit not reached: " + ",".join(r for r, v in fit_ok.items() if not v)
    print("fit", fit_ok, "held", held, k, "/8 ->", verdict, flush=True)
    return dict(log=log, params=dict(P), E={r: ev_[r] for r in ROWS}, Rpre=rp, Rpre_VMS=rv, fit_ok=fit_ok, held=held, k=k, verdict=verdict)
if __name__ == "__main__":
    if sys.argv[1:] == ["v2"]:
        JMODE[0] = "feasible"; out = dict(B2=partB()); json.dump(out, open(R / "reports/census_joint2.json", "w"), indent=1)
    else:
        out = dict(A=partA()); out["B"] = partB(); json.dump(out, open(R / "reports/census_joint.json", "w"), indent=1)
