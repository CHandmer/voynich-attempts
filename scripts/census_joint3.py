"""Registered 2026-12-03 (NOTES): joint test v3, Dhab3 = product-of-factors edge habits + local word reuse."""
import sys, json, random, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, core_syllable as CS, census_joint as J
ROWS = J.ROWS; FIT = ["W3", "W6", "W8", "W5"]; HELD = ["W1", "W2", "W4", "W7", "W9", "W9b"]; VM = J.VM
P = dict(a=1.0, b=1.0, beta=0.0, r=0.0)
def setup():
    global V, PAIRS, PW, CORES, CW, Tr, Fg, cl, PCUM, CCUM
    V = C.vms_pages(); C.set_text_class("Dhab:0")
    toks = [w for p in V for l in p["lines"] for w in l] + [w for p in V for w in p["labels"]]
    d = [CS.dec(w) for w in toks]; pc = collections.Counter((x[0], x[2]) for x in d); cc = collections.Counter(x[1] for x in d)
    PAIRS = list(pc); PW = [pc[k] for k in PAIRS]; CORES = list(cc); CW = [cc[k] for k in CORES]
    Tr = collections.defaultdict(collections.Counter); Fg = collections.Counter()
    for p in V:
        for l in p["lines"]:
            for a, b in zip(l, l[1:]): Tr[C.glyphs(a)[-1]][C.glyphs(b)[0]] += 1; Fg[C.glyphs(b)[0]] += 1
    cl = lambda x: min(len(C.glyphs(x)) if x else 0, 2)
    import itertools; PCUM = list(itertools.accumulate(PW)); CCUM = list(itertools.accumulate(CW))
def gen(seed):
    rng = random.Random(seed); nF = sum(Fg.values())
    def cand():
        while True:
            (pre, suf) = rng.choices(PAIRS, cum_weights=PCUM)[0]; w = pre + rng.choices(CORES, cum_weights=CCUM)[0] + suf
            if w: return w, cl(pre), cl(suf)
    def page(shape):
        lines = []
        for n in shape:
            row, prev = [], None
            for i in range(n):
                pool = row + [w for l in lines[-2:] for w in l]
                if pool and rng.random() < P["r"]: w = rng.choice(pool); row.append(w); prev = (w,) + tuple(cl(x) for x in (CS.dec(w)[0], CS.dec(w)[2])); continue
                cs = [cand() for _ in range(40)]
                if prev is None: w = cs[0]
                else:
                    t = Tr.get(C.glyphs(prev[0])[-1], {}); tt = sum(t.values()) or 1
                    ws = []
                    for (x, p_, s_) in cs:
                        f = C.glyphs(x)[0]; lr = ((t.get(f, 0) + 0.5) / tt) / ((Fg[f] + 0.5) / nF)
                        ws.append((P["a"] if p_ == prev[1] else 1.0) * (P["b"] if s_ == prev[2] else 1.0) * lr ** P["beta"])
                    w = cs[rng.choices(range(40), ws)[0]]
                row.append(w[0]); prev = w
            lines.append(row)
        return lines
    return [dict(lines=page([len(l) for l in p["lines"]]), pstart=list(p["pstart"]), labels=page([len(p["labels"])])[0] if p["labels"] else [], meta=dict(p["meta"])) for p in V]
def ev(Pg, rid, seed, k=None): return C.summarise(C.terms(J.ROW[rid], Pg, random.Random(seed), k or C.K))["E"]
def obj():
    ts = [gen(sd) for sd in (901, 902)]; f = {r: float(np.mean([ev(t, r, sd, 5) for t, sd in zip(ts, (901, 902))])) for r in FIT}
    return sum(((f[r] - VM[r]["E"]) / VM[r]["se"]) ** 2 for r in FIT), f
GRID = dict(a=[1, 1.5, 2, 3, 4, 6], b=[1, 1.5, 2, 3, 4, 6], beta=[0, 0.5, 1, 1.5, 2], r=[0, 0.02, 0.05, 0.1, 0.15])
def main():
    setup(); log = []
    best, _ = obj()
    for pas in range(2):
        for key in ("beta", "a", "b", "r"):
            res = {}
            for v in GRID[key]:
                P[key] = v; sc, f = obj(); res[v] = sc; log.append(dict(P=dict(P), sc=sc, f=f)); print(f"  pass{pas} {key}={v} sc={sc:.1f}", {r: round(f[r], 4) for r in FIT}, flush=True)
            P[key] = min(res, key=res.get)
    print("FINAL", P, flush=True)
    E = {r: [] for r in ROWS}; rp = []
    for sd in range(301, 306):
        t = gen(sd)
        for r in ROWS: E[r].append(ev(t, r, sd))
        rp.append(J.rpre(t, sd)); print("seed", sd, {r: round(E[r][-1], 4) for r in ROWS}, "Rpre", round(rp[-1], 3), flush=True)
    C.set_text_class("VMS"); rv = J.rpre(C.vms_pages(), 1)
    fit_ok = {r: J.inside(E[r], r) for r in FIT}; held = {r: J.inside(E[r], r) for r in HELD}; held["Rpre"] = min(rp) - 0.02 <= rv <= max(rp) + 0.02
    k = sum(held.values()); reached = all(fit_ok.values())
    verdict = ("located: edge habits jointly + local reuse" if k >= 5 else "not located: misses " + ",".join(x for x, v in held.items() if not v)) if reached else "fit not reached: " + ",".join(x for x, v in fit_ok.items() if not v)
    print("fit", fit_ok, "held", held, k, "/7 ->", verdict, flush=True)
    json.dump(dict(params=P, log=log, E=E, Rpre=rp, Rpre_VMS=rv, fit_ok=fit_ok, held=held, k=k, verdict=verdict), open(R / "reports/census_joint3.json", "w"), indent=1)
if __name__ == "__main__": main()
