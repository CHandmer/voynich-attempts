"""Pre-registered (NOTES 2026-11-23): neighbour joinability J across VMS, nulls, 40 natural texts, generators. -> data/out_joinability.json"""
import sys, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; G = "-gemini/collab/gemini"; sys.path[:0] = [G, str(R / "scripts"), str(R)]
def J(lines, seed=0):
    rng = random.Random(seed); cnt = collections.Counter(w for l in lines for w in l); att = {w for w, c in cnt.items() if c >= 2}
    inter = [w for l in lines for w in l[1:-1]] or [w for l in lines for w in l]; real, nul = [], []
    for l in lines:
        for i, w in enumerate(l):
            real.append((i + 1 < len(l) and w + l[i + 1] in att) or (i > 0 and l[i - 1] + w in att))
            nul.append(np.mean([(w + rng.choice(inter)) in att or (rng.choice(inter) + w) in att for _ in range(10)]))
    return float(np.mean(real) / np.mean(nul)), float(np.mean(real)), float(np.mean(nul))
def cap(lines, n=35000):
    out, k = [], 0
    for l in lines:
        out.append(l); k += len(l)
        if k >= n: break
    return out
def job(a):
    kind, name, seed = a
    if kind == "nat":
        from ivtff_parser import load_comparison_corpora
        import genre_wordorder as GW
        C = load_comparison_corpora(min_tokens=20000); ls = [l for p in GW.wrap([C[name][1][:35000]], 0).values() for l in p]
    elif kind == "gem":
        import p3_ruler as P3
        P3.setup(); cfg = (0.44, 0.72, 0.4) if name == "default" else (0.2, 0.72, 1.0)
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, copy_prob=cfg[0], mutate_prob=cfg[1], lag1_exact_avoid=cfg[2], seed=seed); ls = cap([l for _, _, x in sp for l in x])
    elif kind == "timm":
        ls = [l.split() for l in open(R / f"data/timm_port/{name}_seed{seed}_35k.txt") if not l.startswith("#") and l.strip()]
    else:
        from ivtff_parser import RAW_DIR, parse_ivtff
        ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
        fs = {"full": ZL, "A": [f for f in ZL if f.language == "A"], "B": [f for f in ZL if f.language == "B"], "even": ZL[0::2], "odd": ZL[1::2]}[name]
        ls = [list(l.words) for f in fs for l in f.loci if l.locus_type == "P" and l.words]
        if kind == "shuf": r = random.Random(seed); ls = [r.sample(l, len(l)) for l in ls]
    return a, J(ls, seed)
if __name__ == "__main__":
    names = json.load(open(R / "data/out_heldout_pairs.json"))["texts"]; nat = [k for k in names if not k.startswith(("VMS", "vms", "gen", "ctrl"))]
    jobs = [("vms", n, 0) for n in ("full", "A", "B", "even", "odd")] + [("shuf", "full", s) for s in range(3)] + [("nat", n, 0) for n in nat] \
         + [("gem", c, s) for c in ("default", "best") for s in (1, 2, 3)] + [("timm", c, s) for c in ("page", "position") for s in (1, 3, 7, 11, 55)]
    with ProcessPoolExecutor(10) as ex: res = list(ex.map(job, jobs))
    out = {f"{k}:{n}:{s}": dict(J=j[0], real=j[1], null=j[2]) for (k, n, s), j in res}
    for key, v in sorted(out.items(), key=lambda t: -t[1]["J"]): print(f"{key:40s} J {v['J']:.2f} (real {v['real']:.3f} null {v['null']:.3f})")
    natmax = max(v["J"] for k, v in out.items() if k.startswith("nat:")); vm = {n: out[f"vms:{n}:0"]["J"] for n in ("full", "A", "B", "even", "odd")}
    out["_summary"] = dict(nat_max=natmax, n_nat=len(nat), vms=vm, prediction_holds=all(x > natmax for x in vm.values()))
    print(out["_summary"]); json.dump(out, open(R / "data/out_joinability.json", "w"), indent=1)
