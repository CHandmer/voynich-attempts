"""Analysis of ft_transfer runs (pre-registered + amended NOTES 2026-11-25). Primary statistic: paired relative gain
D = Grel(text) - Grel(shuf:text), Grel = (bpc_rand - bpc_pre) / bpc_rand (bpc_min, held-out interleaved blocks). Gates on controls first;
VMS rows read only if both pass. -> data/out_ft_transfer.json. python -I."""
import sys, json, pathlib
import numpy as np
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import ft_transfer as F
def g(name, s, metric="bpc_min", rel=True):
    ra, rb = json.load(open(F.fn(name, "rand", s))), json.load(open(F.fn(name, "pre", s)))
    a, b = (ra[metric], rb[metric]) if metric != "early" else (dict(ra["curve"])[100], dict(rb["curve"])[100])
    return (a - b) / a if rel else a - b
def D(t, s, **kw): return g(t, s, **kw) - g("shuf:" + t, s, **kw)
if __name__ == "__main__":
    NAT = F.NAT_SEEN + F.NAT_LOW; S = range(len(F.SEEDS))
    d = {t: [D(t, s) for s in S] for t in NAT + F.GEN}; m = {t: float(np.mean(v)) for t, v in d.items()}
    sd = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in d.values()])))
    pl = {x: [g("plain:" + x, s) - g(x, s) for s in S] for x in ("English", "Latin")}
    pw = float(np.mean([v > 0 for vs in pl.values() for v in vs])); gateP = pw >= 5 / 6
    npos = sum(m[t] > 0 for t in NAT); auc = float(np.mean([m[a] > m[b] for a in NAT for b in F.GEN])); gateD = npos >= 14 and auc >= 0.9
    print("D mean", {k: round(v, 4) for k, v in m.items()}, "\nseed sd", round(sd, 4), "| planted plain-ciphered", {k: [round(x, 4) for x in v] for k, v in pl.items()},
          "power", round(pw, 3), "gateP", gateP, "| nat D>0", npos, "/16 AUC nat>gen", round(auc, 3), "gateD", gateD, flush=True)
    print("seen", round(np.mean([m[t] for t in F.NAT_SEEN]), 4), "low-resource", round(np.mean([m[t] for t in F.NAT_LOW]), 4),
          "| raw Grel nat", round(np.mean([g(t, s) for t in NAT for s in S]), 4), "gen", {t: round(np.mean([g(t, s) for s in S]), 4) for t in F.GEN}, flush=True)
    early = {t: float(np.mean([D(t, s, metric="early") for s in S])) for t in NAT + F.GEN}
    out = dict(D=d, mean=m, seed_sd=sd, planted=pl, power=pw, gateP=gateP, n_pos=npos, auc=auc, gateD=gateD, early=early,
               bits={t: float(np.mean([D(t, s, rel=False) for s in S])) for t in NAT + F.GEN})
    if gateP and gateD:
        dv = [D("VMS", s) for s in S]; mv = float(np.mean(dv)); mn, mx = min(m[t] for t in NAT), max(m[t] for t in F.GEN)
        verdict = "language-like" if mv > mx and mv >= mn else ("generator-like" if mv <= mx and mv < mn else "inconclusive")
        print("VMS D", round(mv, 4), [round(x, 4) for x in dv], "| nat min", round(mn, 4), "gen max", round(mx, 4), "->", verdict,
              "| raw Grel VMS", round(np.mean([g("VMS", s) for s in S]), 4), "early D", round(np.mean([D("VMS", s, metric="early") for s in S]), 4), flush=True)
        out.update(VMS=dv, verdict=verdict)
    else: print("CONTROL GATES FAILED - VMS NOT READ", flush=True)
    json.dump(out, open(pathlib.Path(__file__).resolve().parents[1] / "data/out_ft_transfer.json", "w"), indent=1)
