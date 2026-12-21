"""Registered 2026-12-03 (NOTES): joint test v4, Dhab4 = Dhab3 + copy-and-modify reuse + exact-prefix avoidance."""
import sys, json, random, pathlib, collections, itertools, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, core_syllable as CS, census_joint as J, census_joint3 as J3
ROWS = J.ROWS; FIT = ["W3", "W6", "W8", "W5", "W2"]; HELD = ["W1", "W4", "W7", "W9", "W9b"]; VM = J.VM
P = dict(a=1.0, b=1.0, beta=1.0, g=1.0, r=0.0, m=0.0)
def setup():
    global GL, GW
    J3.setup(); g = collections.Counter(x for p in J3.V for l in p["lines"] for w in l for x in C.glyphs(w)); GL = list(g); GW = list(itertools.accumulate(g[k] for k in GL))
def info(w): d = CS.dec(w); return (w, J3.cl(d[0]), J3.cl(d[2]), d[0])
def edit(w, rng):
    gs = list(C.glyphs(w)); k = rng.randrange(3); i = rng.randrange(len(gs)); x = rng.choices(GL, cum_weights=GW)[0]
    if k == 0: gs[i] = x
    elif k == 1: gs.insert(i, x)
    elif len(gs) > 1: del gs[i]
    return "".join(gs) or w
def gen(seed):
    rng = random.Random(seed); nF = sum(J3.Fg.values())
    def cand():
        while True:
            (pre, suf) = rng.choices(J3.PAIRS, cum_weights=J3.PCUM)[0]; w = pre + rng.choices(J3.CORES, cum_weights=J3.CCUM)[0] + suf
            if w: return (w, J3.cl(pre), J3.cl(suf), pre)
    def page(shape):
        lines = []
        for n in shape:
            row, prev = [], None
            for i in range(n):
                pool = row + [w for l in lines[-2:] for w in l]
                if pool and rng.random() < P["r"]:
                    w = rng.choice(pool)
                    if rng.random() < P["m"]: w = edit(w, rng)
                    row.append(w); prev = info(w); continue
                cs = [cand() for _ in range(40)]
                if prev is None: w = cs[0]
                else:
                    t = J3.Tr.get(C.glyphs(prev[0])[-1], {}); tt = sum(t.values()) or 1; ws = []
                    for (x, p_, s_, pre) in cs:
                        f = C.glyphs(x)[0]; lr = ((t.get(f, 0) + 0.5) / tt) / ((J3.Fg[f] + 0.5) / nF)
                        ws.append((P["a"] if p_ == prev[1] else 1.0) * (P["b"] if s_ == prev[2] else 1.0) * (P["g"] if pre == prev[3] else 1.0) * lr ** P["beta"])
                    w = cs[rng.choices(range(40), ws)[0]]
                row.append(w[0]); prev = w
            lines.append(row)
        return lines
    return [dict(lines=page([len(l) for l in p["lines"]]), pstart=list(p["pstart"]), labels=page([len(p["labels"])])[0] if p["labels"] else [], meta=dict(p["meta"])) for p in J3.V]
def ev(Pg, rid, seed, k=None): return C.summarise(C.terms(J.ROW[rid], Pg, random.Random(seed), k or C.K))["E"]
RPV = None
def obj():
    ts = [gen(sd) for sd in (901, 902)]; f = {r: float(np.mean([ev(t, r, sd, 5) for t, sd in zip(ts, (901, 902))])) for r in FIT}
    f["Rpre"] = float(np.mean([J.rpre(t, sd) for t, sd in zip(ts, (901, 902))]))
    sc = sum(((f[r] - VM[r]["E"]) / VM[r]["se"]) ** 2 for r in FIT) + ((f["Rpre"] - RPV) / 0.01) ** 2
    return sc, f
GRID = dict(a=[1, 1.25, 1.5, 2, 3], b=[1, 1.1, 1.2, 1.3, 1.4, 1.5, 2], beta=[0.5, 0.75, 1, 1.25, 1.5], g=[0.5, 0.7, 0.85, 1], r=[0, 0.03, 0.05, 0.08, 0.12, 0.18], m=[0, 0.25, 0.5, 0.75, 1])
def main():
    global RPV
    setup(); C.set_text_class("VMS"); RPV = J.rpre(C.vms_pages(), 1); C.set_text_class("Dhab:0"); print("VMS Rpre", round(RPV, 4), flush=True)
    P.update(a=1.5, b=1.0, beta=1.0, r=0.05); log = []
    for pas in range(2):
        for key in ("beta", "a", "b", "g", "r", "m"):
            res = {}
            for v in GRID[key]:
                P[key] = v; sc, f = obj(); res[v] = sc; log.append(dict(P=dict(P), sc=sc, f=f)); print(f"  pass{pas} {key}={v} sc={sc:.1f}", {r: round(x, 4) for r, x in f.items()}, flush=True)
            P[key] = min(res, key=res.get)
    print("FINAL", P, flush=True)
    E = {r: [] for r in ROWS}; rp = []
    for sd in range(301, 306):
        t = gen(sd)
        for r in ROWS: E[r].append(ev(t, r, sd))
        rp.append(J.rpre(t, sd)); print("seed", sd, {r: round(E[r][-1], 4) for r in ROWS}, "Rpre", round(rp[-1], 3), flush=True)
    fit_ok = {r: J.inside(E[r], r) for r in FIT}; fit_ok["Rpre"] = min(rp) - 0.02 <= RPV <= max(rp) + 0.02
    held = {r: J.inside(E[r], r) for r in HELD}; k = sum(held.values())
    verdict = ("located" if (k >= 4 and held["W9"]) else "not located: misses " + ",".join(x for x, v in held.items() if not v)) if all(fit_ok.values()) else "fit not reached: " + ",".join(x for x, v in fit_ok.items() if not v)
    print("fit", fit_ok, "held", held, k, "/5 ->", verdict, flush=True)
    json.dump(dict(params=P, log=log, E=E, Rpre=rp, Rpre_VMS=RPV, fit_ok=fit_ok, held=held, k=k, verdict=verdict), open(R / "reports/census_joint4.json", "w"), indent=1)
if __name__ == "__main__": main()
