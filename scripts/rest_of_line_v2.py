"""Pre-registered (NOTES 2026-11-24): rest-of-line screen v2. Statistic = gain(text) - mean gain(5 page-shuffles of the same text).
Planted controls (onset <- line's first word; ending <- commonest earlier ending) gate the VMS, which is scored only if the gate passes.
-> data/out_rest_of_line_v2.json. python -I, 2 workers."""
import sys, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R_ = pathlib.Path(__file__).resolve().parents[1]; D = R_ / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R_ / "scripts"), str(R_)]
import info_ledger as IL, rest_of_line as RL
NS = 5; PCTRL = ["wrap:med:lat_med_herbal", "wrap:med:enm", "wrap:med:ces_old"]; RHOS = [0.05, 0.1, 0.2]; PSEEDS = 3
PLANT = {"O": ("onset", "X1 first char of line's first word"), "E": ("end", "X5 commonest feature among earlier words")}
def excess(pages, seed0=0):
    real = RL.screen(pages); nulls = [RL.screen(RL.page_shuffle(pages, seed0 + s)) for s in range(NS)]; out = {}
    for t in RL.TG:
        for x in RL.X:
            nv = [n[t][x] for n in nulls]; out[f"{t} | {x}"] = dict(E=real[t][x] - float(np.mean(nv)), null_sd=float(np.std(nv)), gain=real[t][x])
    return out
def detected(e): return e["E"] >= max(0.02, 3 * e["null_sd"])
def plant(pages, kind, rho, seed):
    rng = random.Random(seed); f = collections.Counter(w for p, s, ls in pages for ws, _, _ in ls for w in ws)
    by = collections.defaultdict(list)
    for w, c in f.items(): by[(w[:1], "O")].append((w, c)); by[(w[-1:], "E")].append((w, c))
    pick = lambda key: rng.choices([w for w, _ in by[key]], [c for _, c in by[key]])[0] if by.get(key) else None
    out = []
    for p, s, ls in pages:
        nl = []
        for ws, ps, st in ls:
            ws = list(ws)
            for i in range(1, len(ws)):
                if rng.random() < rho:
                    key = (ws[0][:1], "O") if kind == "O" else (RL.mode([w[-1:] for w in ws[:i]]), "E"); w = pick(key)
                    if w: ws[i] = w
            nl.append((ws, ps, st))
        out.append((p, s, nl))
    return out
def ctrl_job(a):
    name, kind, rho, seed = a; pg = IL.get(name)
    if kind: pg = plant(pg, kind, rho, seed)
    return a, excess(pg, 100 * seed)
def vms_job(name):
    if name in ("VMS A", "VMS B"): pg = [x for x in IL.get("VMS") if x[1].startswith(name[-1] + "|")]
    else: pg = IL.get(name)
    return name, excess(pg)
if __name__ == "__main__":
    from ivtff_parser import load_comparison_corpora
    corp = ["wrap:" + c for c in sorted(load_comparison_corpora(min_tokens=20000))]
    jobs = [(c, k, r, s) for c in PCTRL for k in PLANT for r in RHOS for s in range(PSEEDS)] + [(c, None, 0, 0) for c in corp] + [(g, None, 0, 0) for g in ("gen:Timm", "gen:Gemini")]
    with ProcessPoolExecutor(2) as ex: CR = dict(ex.map(ctrl_job, jobs))
    power = {}
    for k, (t, x) in PLANT.items():
        for r in RHOS:
            per = {c: float(np.mean([detected(CR[(c, k, r, s)][f"{t} | {x}"]) for s in range(PSEEDS)])) for c in PCTRL}
            Es = [CR[(c, k, r, s)][f"{t} | {x}"]["E"] for c in PCTRL for s in range(PSEEDS)]
            base = [CR[(c, None, 0, 0)][f"{t} | {x}"]["E"] for c in PCTRL]
            power[f"{k} rho={r}"] = dict(detect=per, E_mean=float(np.mean(Es)), E_unplanted=base); print(k, r, per, round(float(np.mean(Es)), 3), [round(b, 3) for b in base], flush=True)
    gate = all(sum(power[f"{k} rho=0.2"]["detect"][c] >= 0.8 for c in PCTRL) >= 2 for k in PLANT)
    nat = {c: CR[(c, None, 0, 0)] for c in corp}; gens = {g: CR[(g, None, 0, 0)] for g in ("gen:Timm", "gen:Gemini")}
    out = dict(power=power, gate=gate, naturals=nat, generators=gens); print("GATE", gate, flush=True)
    if gate:
        with ProcessPoolExecutor(2) as ex: V = dict(ex.map(vms_job, ["VMS", "VMS A", "VMS B"]))
        out["vms"] = V; verdict = {}
        for key in V["VMS"]:
            v = V["VMS"][key]; a = V["VMS A"][key]["E"]; b = V["VMS B"][key]["E"]; nm = [nat[c][key]["E"] for c in corp]
            verdict[key] = dict(E=v["E"], A=a, B=b, sd=v["null_sd"], named=bool(detected(v) and a >= 0.01 and b >= 0.01), distinctive=bool(min(v["E"], a, b) > max(nm)),
                                nat_median=float(np.median(nm)), nat_max=float(max(nm)), timm=gens["gen:Timm"][key]["E"], gemini=gens["gen:Gemini"][key]["E"])
            print(f"{key:50s} VMS {v['E']:+.3f} (sd {v['null_sd']:.3f}) A {a:+.3f} B {b:+.3f} | nat med {np.median(nm):+.3f} max {max(nm):+.3f} | Timm {verdict[key]['timm']:+.3f} Gem {verdict[key]['gemini']:+.3f}"
                  + ("  NAMED" if verdict[key]["named"] else "") + ("  DISTINCTIVE" if verdict[key]["distinctive"] else ""), flush=True)
        out["verdict"] = verdict; out["named_total"] = sum(v["E"] for v in verdict.values() if v["named"])
    else: print("GATE FAILED: VMS not scored")
    json.dump(out, open(D / "out_rest_of_line_v2.json", "w"), indent=1, default=str)
