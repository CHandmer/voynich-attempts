"""Registered 2026-12-04 (NOTES): joint test v6, Dhab6 = Timm & Schinner self-citation generator (page source chooser, its own structured
morphs) with the neighbour habits applied as a choice among K candidate morphs (each from an independently chosen source)."""
import sys, json, random, pathlib, collections, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import census as C, census_joint as J, census_joint3 as J3, census_joint4 as J4
from timm_port.config import Config
from timm_port.generator import SelfCitationTextGenerator
from timm_port.run import build_props
import vert_copy_audit as VA
ROWS = J.ROWS; FIT = ["W3", "W6", "W8"]; HELD = ["W1", "W2", "W4", "W5", "W7", "W9", "W9b"]; VM = J.VM
P = dict(K=1, a=1.0, b=1.0, g=1.0, beta=0.0)
INFO = {}
def info(w):
    if w not in INFO: INFO[w] = J4.info(w)
    return INFO[w]
def setup(): J4.setup()
def weight(w, prev, nF):
    t = J3.Tr.get(C.glyphs(prev)[-1], {}); tt = sum(t.values()) or 1
    _, p_, s_, pre = info(w); _, pp, ps, ppre = info(prev); f = C.glyphs(w)[0]
    lr = ((t.get(f, 0) + 0.5) / tt) / ((J3.Fg[f] + 0.5) / nF)
    return (P["a"] if p_ == pp else 1.0) * (P["b"] if s_ == ps else 1.0) * (P["g"] if pre == ppre else 1.0) * lr ** P["beta"]
def run_timm(props):
    cfg = Config(props); g = SelfCitationTextGenerator(cfg); ch = cfg.sourceGroupChooser; mo = cfg.groupMorpher
    orig_choose, orig_morph = ch.chooseSourceGroup, mo.morphGroup; last = {}; nF = sum(J3.Fg.values()); rng = random.Random(int(props.get("method.random.pseudo.seed", 0)) + 7)
    def choose(*a):
        last["a"] = a; return orig_choose(*a)
    def morph(src, prev, pI, lI):
        first = orig_morph(src, prev, pI, lI)
        if P["K"] <= 1 or prev is None or lI or "a" not in last: return first
        cands = [first] + [orig_morph(orig_choose(*last["a"]), prev, pI, lI) for _ in range(P["K"] - 1)]
        cands = [c for c in cands if len(c) > 0 and c[0].glyphGroup]
        if not cands: return first
        ws = [weight(c[0].glyphGroup, prev.glyphGroup, nF) for c in cands]
        return cands[rng.choices(range(len(cands)), ws)[0]]
    ch.chooseSourceGroup, mo.morphGroup = choose, morph
    return g.run()
def gen(seed):
    V = J3.V; N = C.ntok(V); p = build_props(VA.CONF, seed=seed, source_chooser="page"); probe = int(N / 7) + 50
    while True:
        p["text.lines_to_create"] = str(probe); lines = run_timm(dict(p))
        if sum(len(l.split()) for l in lines) >= N + 50: break
        probe = int(probe * 1.25) + 10
    L, n = [], 0
    for l in lines:
        if not l.split(): continue
        if n >= N: break
        L.append(l.split()); n += len(L[-1])
    return C.stretch_meta([dict(lines=L[i:i + C.LPP]) for i in range(0, len(L), C.LPP)], V)
def ev(Pg, rid, seed, k=None): return C.summarise(C.terms(J.ROW[rid], Pg, random.Random(seed), k or C.K))["E"]
RPV = None
def obj():
    ts = [gen(sd) for sd in (901, 902)]; f = {r: float(np.mean([ev(t, r, sd, 5) for t, sd in zip(ts, (901, 902))])) for r in FIT}
    f["Rpre"] = float(np.mean([J.rpre(t, sd) for t, sd in zip(ts, (901, 902))]))
    return sum(((f[r] - VM[r]["E"]) / VM[r]["se"]) ** 2 for r in FIT) + ((f["Rpre"] - RPV) / 0.01) ** 2, f
GRID = {"K": [4, 8, 16], "beta": [0.5, 1, 1.25, 1.5, 2], "ag": [(a, g) for a in (1, 1.5, 2, 3) for g in (0.6, 0.8, 1)], "b": [1, 1.25, 1.5, 2]}
def setp(k, v):
    if k == "ag": P["a"], P["g"] = v
    else: P[k] = v
def evaluate(tag):
    E = {r: [] for r in ROWS}; rp = []
    for sd in range(301, 306):
        t = gen(sd)
        for r in ROWS: E[r].append(ev(t, r, sd))
        rp.append(J.rpre(t, sd)); print(tag, "seed", sd, {r: round(E[r][-1], 4) for r in ROWS}, "Rpre", round(rp[-1], 3), flush=True)
    z = {r: float((np.median(E[r]) - VM[r]["E"]) / VM[r]["se"]) for r in ROWS}; rms = float(np.sqrt(np.mean([v * v for v in z.values()])))
    cons = {r: J.inside(E[r], r) for r in ROWS}; cons["Rpre"] = min(rp) - 0.02 <= RPV <= max(rp) + 0.02
    print(tag, "RMS z", round(rms, 2), " ".join(f"{r}:{z[r]:+.1f}" for r in ROWS), "cons", sum(cons.values()), "/11", flush=True)
    return dict(E=E, Rpre=rp, z=z, rms=rms, cons=cons)
def main():
    global RPV
    setup(); C.set_text_class("VMS"); RPV = J.rpre(C.vms_pages(), 1); C.set_text_class("Dhab:0"); print("VMS Rpre", round(RPV, 4), flush=True)
    P.update(K=8, beta=1.0, a=1.5, g=0.8, b=1.0); log = []
    for pas in range(2):
        for key in ("K", "beta", "ag", "b"):
            res = {}
            for v in GRID[key]:
                setp(key, v); sc, f = obj(); res[v] = sc; log.append(dict(P=dict(P), sc=sc, f=f)); print(f"  pass{pas} {key}={v} sc={sc:.1f}", {r: round(x, 4) for r, x in f.items()}, flush=True)
            setp(key, min(res, key=res.get))
    fit = dict(P); print("FINAL", fit, flush=True)
    main_ev = evaluate("DHAB6"); P.update(K=1); ref = evaluate("TIMM_K1"); P.update(fit)
    rms, z = main_ev["rms"], main_ev["z"]
    verdict = "SUBSTANTIAL" if (rms <= 3.0 and abs(z["W9"]) <= 2 and abs(z["W9b"]) <= 2) else ("PARTIAL" if rms < 4.3 else "FAIL")
    print("VERDICT", verdict, "RMS", round(rms, 2), flush=True)
    json.dump(dict(params=fit, log=log, dhab6=main_ev, timm_k1=ref, Rpre_VMS=RPV, verdict=verdict), open(R / "reports/census_joint6.json", "w"), indent=1)
if __name__ == "__main__": main()
