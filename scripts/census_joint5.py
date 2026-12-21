"""Registered 2026-12-04 (NOTES): joint test v5, Dhab5 = VMS word types + edge habits + prefix avoidance + previous-word copy-and-modify."""
import sys, json, random, pathlib, collections, itertools, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, core_syllable as CS, census_joint as J, census_joint3 as J3, census_joint4 as J4
ROWS = J.ROWS; FIT = ["W3", "W6", "W8", "W5", "W2"]; HELD = ["W1", "W4", "W7", "W9", "W9b"]; VM = J.VM
P = dict(a=1.25, b=1.2, beta=1.0, g=1.0, r=0.05, m=0.25)
def setup():
    global WT, WC
    J4.setup()
    u = collections.Counter(w for p in J3.V for l in p["lines"] for w in l); WT = list(u); WC = list(itertools.accumulate(u[k] for k in WT))
INFO = {}
def info(w):
    if w not in INFO: INFO[w] = J4.info(w)
    return INFO[w]
def gen(seed):
    rng = random.Random(seed); nF = sum(J3.Fg.values())
    def pick(cs, prev):
        t = J3.Tr.get(C.glyphs(prev[0])[-1], {}); tt = sum(t.values()) or 1; ws = []
        for x in cs:
            _, p_, s_, pre = info(x); f = C.glyphs(x)[0]; lr = ((t.get(f, 0) + 0.5) / tt) / ((J3.Fg[f] + 0.5) / nF)
            ws.append((P["a"] if p_ == prev[1] else 1.0) * (P["b"] if s_ == prev[2] else 1.0) * (P["g"] if pre == prev[3] else 1.0) * lr ** P["beta"])
        return cs[rng.choices(range(len(cs)), ws)[0]]
    def page(shape):
        lines = []
        for n in shape:
            row = []
            for i in range(n):
                if not row: w = rng.choices(WT, cum_weights=WC)[0]
                elif rng.random() < P["r"]:
                    src = row[-1] if (len(row) < 2 or rng.random() < 0.7) else row[-2]
                    w = pick([J4.edit(src, rng) if rng.random() < P["m"] else src for _ in range(8)], info(row[-1]))
                else: w = pick(rng.choices(WT, cum_weights=WC, k=40), info(row[-1]))
                row.append(w)
            lines.append(row)
        return lines
    return [dict(lines=page([len(l) for l in p["lines"]]), pstart=list(p["pstart"]), labels=page([len(p["labels"])])[0] if p["labels"] else [], meta=dict(p["meta"])) for p in J3.V]
def ev(Pg, rid, seed, k=None): return C.summarise(C.terms(J.ROW[rid], Pg, random.Random(seed), k or C.K))["E"]
RPV = None
def obj():
    ts = [gen(sd) for sd in (901, 902)]; f = {r: float(np.mean([ev(t, r, sd, 5) for t, sd in zip(ts, (901, 902))])) for r in FIT}
    f["Rpre"] = float(np.mean([J.rpre(t, sd) for t, sd in zip(ts, (901, 902))]))
    return sum(((f[r] - VM[r]["E"]) / VM[r]["se"]) ** 2 for r in FIT) + ((f["Rpre"] - RPV) / 0.01) ** 2, f
GRID = {"beta": [0.75, 1, 1.25], "ag": [(a, g) for a in (1, 1.25, 1.5, 2, 2.5, 3) for g in (0.6, 0.7, 0.8, 0.9, 1)],
        "b": [1, 1.1, 1.2, 1.3, 1.4], "r": [0, 0.05, 0.1, 0.15, 0.2, 0.3], "m": [0, 0.25, 0.5, 0.75, 1]}
def setp(k, v):
    if k == "ag": P["a"], P["g"] = v
    else: P[k] = v
def main():
    global RPV
    setup(); C.set_text_class("VMS"); RPV = J.rpre(C.vms_pages(), 1); C.set_text_class("Dhab:0"); print("VMS Rpre", round(RPV, 4), flush=True)
    log = []
    for pas in range(2):
        for key in ("beta", "ag", "b", "r", "m"):
            res = {}
            for v in GRID[key]:
                setp(key, v); sc, f = obj(); res[v] = sc; log.append(dict(P=dict(P), sc=sc, f=f)); print(f"  pass{pas} {key}={v} sc={sc:.1f}", {r: round(x, 4) for r, x in f.items()}, flush=True)
            setp(key, min(res, key=res.get))
    print("FINAL", P, flush=True)
    E = {r: [] for r in ROWS}; rp = []
    for sd in range(301, 306):
        t = gen(sd)
        for r in ROWS: E[r].append(ev(t, r, sd))
        rp.append(J.rpre(t, sd)); print("seed", sd, {r: round(E[r][-1], 4) for r in ROWS}, "Rpre", round(rp[-1], 3), flush=True)
        if sd == 301:
            import w9_cipher_plants as W
            toks = [w for p in t for l in p["lines"] for w in l]; cg = W.cov(t)
    C.set_text_class("VMS"); cv = W.cov(C.vms_pages()); print("coverage gen", round(cg, 4), "VMS", round(cv, 4), "types", len(set(toks)), "tokens", len(toks), flush=True)
    fit_ok = {r: J.inside(E[r], r) for r in FIT}; fit_ok["Rpre"] = min(rp) - 0.02 <= RPV <= max(rp) + 0.02
    held = {r: J.inside(E[r], r) for r in HELD}; k = sum(held.values())
    verdict = ("located" if (k >= 4 and held["W9"]) else "not located: misses " + ",".join(x for x, v in held.items() if not v)) if all(fit_ok.values()) else "fit not reached: " + ",".join(x for x, v in fit_ok.items() if not v)
    print("fit", fit_ok, "held", held, k, "/5 ->", verdict, flush=True)
    json.dump(dict(params=P, log=log, E=E, Rpre=rp, Rpre_VMS=RPV, cov_gen=cg, cov_vms=cv, types=len(set(toks)), fit_ok=fit_ok, held=held, k=k, verdict=verdict), open(R / "reports/census_joint5.json", "w"), indent=1)
if __name__ == "__main__": main()
