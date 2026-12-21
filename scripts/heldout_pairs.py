"""Pre-registered (NOTES 2026-11-23): held-out word-pair measures HC/HW vs VMS across corpora and generators. -> data/out_heldout_pairs.json"""
import sys, json, random, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
def hcw(pages):
    from pair_transfer import gain
    pages = [p for p in pages if p]; out = {}
    for V, k in (("C", "HC"), ("W", "HW")):
        g = gain([l for p in pages[0::2] for l in p], pages[1::2], V); out[k] = g["gain"]; out[k + "_sd"] = (g["ci"][1] - g["ci"][0]) / 3.29
    return out
def inv(pages):
    from vms.battery_inv import battery_inv, INVU
    b = battery_inv({f"p{i}": p for i, p in enumerate(pages)}, seed=0); return {k: float(b[k]) for k in INVU}
def wrapped(words, n):
    import genre_wordorder as GW
    return list(GW.wrap([list(words)[:n]], 0).values())
def job(a):
    name, words, n = a; pg = wrapped(words, n); r = hcw(pg); r.update(inv(pg)); r["tokens"] = sum(len(l) for p in pg for l in p); return name, r
def trunc_pages(pages, start, n):
    out, c = [], 0
    for p in pages[start:]:
        out.append(p); c += sum(map(len, p))
        if c >= n: break
    return out
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff, load_comparison_corpora
    import genre_wordorder as GW
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    zlp = [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL]; own = [GW.OWN[k] for k in sorted(GW.OWN)]
    NV = sum(len(l) for p in zlp for l in p)
    V = hcw(zlp); V.update(inv(zlp)); O = hcw(own); O.update(inv(own))
    inv_ref = json.load(open(R / "data/out_invariant_recheck.json")); INVTOL = inv_ref["tol"]
    tol = {k: max(3 * V[k + "_sd"], abs(V[k] - O[k])) for k in ("HC", "HW")}; tol.update({k: INVTOL[k] for k in INVTOL if k in V})
    print("VMS ZL", {k: round(v, 4) for k, v in V.items()}, "\nown", {k: round(v, 4) for k, v in O.items()}, "\ntol", {k: round(v, 4) for k, v in tol.items()}, flush=True)
    C = load_comparison_corpora(min_tokens=20000)
    jobs = [(k, C[k][1], NV) for k in C]
    with ProcessPoolExecutor(8) as ex: res = dict(ex.map(job, jobs))
    import p3_ruler as P3
    P3.setup(); gens = {}
    for nm, kw in (("Gemini generator (defaults)", {}), ("Gemini generator (best held-out setting)", dict(copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0))):
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42, **kw); pg = [ls for _, _, ls in sp]; r = hcw(pg); r.update(inv(pg)); gens[nm] = r
    rng = random.Random(0); sh = []
    for p in zlp:
        ws = [w for l in p for w in l]; rng.shuffle(ws); i = 0; q = []
        for l in p: q.append(ws[i:i + len(l)]); i += len(l)
        sh.append(q)
    r = hcw(sh); r.update(inv(sh)); gens["[null] VMS shuffled within page"] = r
    timm = [l.split() for l in open(R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    tp = [timm[i:i + 29] for i in range(0, len(timm), 29)]; NT = sum(map(len, timm)); TR = hcw(tp); TR.update(inv(tp))
    win = []
    for st in (0, len(zlp) // 3, 2 * len(zlp) // 3): w = trunc_pages(zlp, st, NT); x = hcw(w); x.update(inv(w)); win.append(x)
    keys = ["HC", "HW"] + [k for k in INVTOL if k in V]
    def inside(r, ref=None):
        if ref is None: return {k: abs(r[k] - V[k]) <= tol[k] for k in keys}
        return {k: min(w[k] for w in ref) - tol[k] <= r[k] <= max(w[k] for w in ref) + tol[k] for k in keys}
    out = {"vms": V, "own": O, "tol": tol, "texts": {}, "generators": {}, "timm": dict(stats=TR, windows=win)}
    print(f"\n{'text':44s}   HC      HW   | in HC HW | in /8")
    for nm, r in sorted(res.items(), key=lambda kv: kv[1]["HW"]):
        ins = inside(r); out["texts"][nm] = dict(stats=r, inside=ins); print(f"{nm[:44]:44s} {r['HC']:+.4f} {r['HW']:+.4f} | {int(ins['HC'])}  {int(ins['HW'])} | {sum(ins.values())}/8")
    for nm, r in gens.items():
        ins = inside(r); out["generators"][nm] = dict(stats=r, inside=ins); print(f"{nm[:44]:44s} {r['HC']:+.4f} {r['HW']:+.4f} | {int(ins['HC'])}  {int(ins['HW'])} | {sum(ins.values())}/8 missing {[k for k in keys if not ins[k]]}")
    ti = inside(TR, win); out["timm"]["inside"] = ti
    print(f"{'Timm & Schinner shipped (size-matched band)':44s} {TR['HC']:+.4f} {TR['HW']:+.4f} | {int(ti['HC'])}  {int(ti['HW'])} | {sum(ti.values())}/8 missing {[k for k in keys if not ti[k]]}  (VMS windows HW {[round(w['HW'],3) for w in win]})")
    p1 = not any(v["inside"]["HC"] and v["inside"]["HW"] for v in out["texts"].values())
    p2 = not any(out["generators"][g]["inside"]["HW"] for g in out["generators"] if "Gemini" in g) and not ti["HW"]
    p3 = not out["generators"]["[null] VMS shuffled within page"]["inside"]["HW"]
    out["predictions"] = dict(no_natural_inside_both=p1, no_generator_inside_HW=p2, null_outside_HW=p3); print("predictions", out["predictions"])
    json.dump(out, open(R / "data/out_heldout_pairs.json", "w"), indent=1, default=float)
