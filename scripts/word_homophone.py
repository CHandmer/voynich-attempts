"""Pre-registered (NOTES 2026-11-23): word-homophone keys on natural text vs the VMS's XC/XW + six INVU. -> data/out_word_homophone.json"""
import sys, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
from heldout_pairs_v2 import excess, wrapped
from heldout_pairs import inv
def encode(pages, kind, par, seed=0):
    rng = random.Random(seed); c = collections.Counter(w for p in pages for l in p for w in l)
    k = {w: (par if kind == "const" else max(1, round(n / par))) for w, n in c.items()}
    return [[[f"{w}~{rng.randrange(k[w])}" for w in l] for l in p] for p in pages]
def job(a):
    name, words, kind, par = a; pg = encode(wrapped(words, 35000), kind, par); r = excess(pg); r.update(inv(pg)); return name, kind, par, r
if __name__ == "__main__":
    from ivtff_parser import load_comparison_corpora
    C = load_comparison_corpora(min_tokens=20000); V2 = json.load(open(R / "data/out_heldout_pairs_v2.json"))
    V = next(r for r in V2["rows"] if r["name"] == "VMS ZL"); tol = dict(V2["tol"]); IT = json.load(open(R / "data/out_invariant_recheck.json"))["tol"]
    P = json.load(open(R / "data/out_p3_ruler_v2.json"))["full"]; ref = {**{k: V[k] for k in ("XC", "XW")}, **{k: P[k] for k in IT if k in P}}; tol.update({k: IT[k] for k in IT if k in P})
    keys = ["XC", "XW"] + [k for k in IT if k in P]
    jobs = [(nm, C[nm][1], kind, par) for nm in ("med:lat_med_herbal", "bible:Italian", "med:dum") for kind, ps in (("const", (1, 2, 3, 4, 6, 8)), ("prop", (3, 10, 30, 100))) for par in ps]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
    out = {"ref": ref, "tol": tol, "rows": []}
    print("VMS", {k: round(ref[k], 4) for k in keys})
    for nm, kind, par, r in res:
        ins = {k: abs(r[k] - ref[k]) <= tol[k] for k in keys}; out["rows"].append(dict(text=nm, kind=kind, par=par, stats=r, inside=ins, n_inside=sum(ins.values())))
        print(f"{nm:20s} {kind:5s} {par:4d} | " + " ".join(f"{k.split('_')[0]}={r[k]:+.3f}{'' if ins[k] else '*'}" for k in keys) + f" | {sum(ins.values())}/8", flush=True)
    best = max(out["rows"], key=lambda r: r["n_inside"]); out["fits"] = best["n_inside"] >= 7
    print("best", best["text"], best["kind"], best["par"], best["n_inside"], "missing", [k for k in keys if not best["inside"][k]], "->", "FITS" if out["fits"] else "REFUTED as parametrised")
    json.dump(out, open(R / "data/out_word_homophone.json", "w"), indent=1, default=float)
