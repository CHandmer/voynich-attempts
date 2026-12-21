"""Applies the registered decision rules (NOTES 2026-11-23 periodicity pre-registration) to data/out_periodicity_*.json; prints tables, writes verdicts into data/out_periodicity.json."""
import json, pathlib, collections
import numpy as np
D = pathlib.Path(__file__).resolve().parents[1] / "data"
ld = lambda p: json.load(open(D / f"out_periodicity_{p}.json")) if (D / f"out_periodicity_{p}.json").exists() else None
V, C, PL, PW, G = ld("vms"), ld("compare"), ld("planted_L"), ld("planted_W"), ld("gemini")
out = {}
# gate 4: wrapped prose claims, per (level, mode)
lev = lambda sn: "W" if sn == "W" else ("L-N" if sn.endswith("N") else "L-S")
gate = collections.defaultdict(list)
if C:
    print("== comparison texts: claims (run / within-line), N1 max comb z ==")
    for nm, r in C.items():
        for sn in ("W", "T0-N", "T0-S"):
            if sn not in r: continue
            cl = r[sn]["claims"]
            print(f"{nm:28s} {sn:5s} run {cl['run']['claimed'][:6]} wl {cl['wl']['claimed']}  N1 maxz {r[sn]['N1']['comb']['max_z']:.2f} (p{r[sn]['N1']['comb']['top'][0]['p']})  N2 maxz {r[sn]['N2']['comb']['max_z']:.2f}")
            if nm.startswith("prose:"):
                for mode in ("run", "wl"):
                    if cl[mode]["claimed"]: gate[(lev(sn), mode)].append(nm)
    out["gate4_failures"] = {f"{k[0]}|{k[1]}": v for k, v in gate.items()}
    print("gate-4 failures (stream type -> prose texts with claims):", dict(out["gate4_failures"]))
if V:
    print("\n== VMS claims ==")
    rows = []
    for sub, r in V.items():
        for sn, s in r.items():
            if not isinstance(s, dict) or "claims" not in s: continue
            for mode in ("run", "wl"):
                c = s["claims"][mode]; void = bool(gate.get((lev(sn), mode)))
                rows.append(dict(subset=sub, stream=sn, mode=mode, candidates=c["candidates"], claimed=c["claimed"], gate_void=void,
                                 n1_maxz=s["N1"]["comb" if mode == "run" else "wl_comb"]["max_z"], n1_pfw=s["N1"]["comb" if mode == "run" else "wl_comb"]["p_fw"],
                                 other_maxz=s["N2" if mode == "run" else "N3"]["comb" if mode == "run" else "wl_comb"]["max_z"]))
                print(f"{sub:4s} {sn:5s} {mode:3s} cand {c['candidates'][:6]} claimed {c['claimed']} {'VOID(gate4)' if void and c['claimed'] else ''} N1 maxz {rows[-1]['n1_maxz']} pfw {rows[-1]['n1_pfw']}")
    out["vms_rows"] = rows
def ptab(P, title):
    print(f"\n== planted power: {title} ==")
    t = P["power"]; keys = sorted(t, key=lambda k: (k.split("|")[0], k.split("|")[1], k.split("|")[3], float(k.split("|")[2])))
    for k in keys: print(f"  {k:28s} {t[k]['power']:.2f} (n {t[k]['n']})")
    return t
def rule12(P):
    t = collections.defaultdict(list)
    for r in P["rows"]: k, v, p, s, _ = r["job"]; t[f"{k}|{v}|{p}|{s}"].append(r["rule12"])
    return {k: round(float(np.mean(v)), 3) for k, v in t.items()}
for nm, P in (("L", PL), ("W", PW)):
    if P:
        out[f"power_{nm}_rules12_posthoc"] = r12 = rule12(P)
        print(f"\n== POST HOC: power on rules 1-2 only (no halves), {nm} ==")
        for k in sorted(r12, key=lambda k: (k.split("|")[0], k.split("|")[1], k.split("|")[3], float(k.split("|")[2]))): print(f"  {k:28s} {r12[k]:.2f}  (registered {P['power'][k]['power']:.2f})")
if PL: out["power_L"] = ptab(PL, "letters (Vigenere)")
if PW: out["power_W"] = ptab(PW, "words (codebook, table)")
if G:
    print("\n== Gemini even/odd ==")
    for nm in [k for k in G if not k.startswith("G0") and k != "B_subsamples_at_A_size"]:
        r = G[nm]; print(f"{nm:24s} n {r['n_words']:6d} " + " | ".join(f"{nl}: " + " ".join(f"{c} {r[nl][c]['excess']:+.4f} p{r[nl][c]['p']:.3f}" for c in ("C_main", "C_osc", "C_k2", "Q10")) for nl in ("N0", "N1", "N3", "N2") if nl in r))
    s = G["B_subsamples_at_A_size"]
    for c in ("C_main", "C_osc", "C_k2", "Q10"):
        ps = [x[c]["p"] for x in s]; ex = [x[c]["excess"] for x in s]
        print(f"  B@A-size {c}: power {np.mean([p <= 0.01 for p in ps]):.2f}, 5th pct excess {np.percentile(ex, 5):+.4f}; A excess {G['A']['N1'][c]['excess']:+.4f}")
full = {p: ld(p) for p in ("vms", "compare", "gemini")}; full["report"] = out; full["note"] = "planted per-replicate rows are in out_periodicity_planted_{L,W}.json"
json.dump(full, open(D / "out_periodicity.json", "w"), indent=1)
