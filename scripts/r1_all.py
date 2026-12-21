"""Owed check (advisor 2026-11-23): edge-fixed lag-1 self-repeat ratio R1 on all natural texts (wrapped, 35k), as self_follow_v2. -> data/out_r1_all.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
def job(name):
    from ivtff_parser import load_comparison_corpora
    import genre_wordorder as GW
    from self_follow_v2 import analyse
    C = load_comparison_corpora(min_tokens=20000); ls = [l for p in GW.wrap([C[name][1][:35000]], 0).values() for l in p]
    o = analyse((name, ls))["lag1"]["overall"]; return name, o
if __name__ == "__main__":
    names = [k for k in json.load(open(R / "data/out_heldout_pairs.json"))["texts"] if not k.startswith(("VMS", "vms", "gen", "ctrl"))]
    with ProcessPoolExecutor(12) as ex: res = dict(ex.map(job, names))
    for k, v in sorted(res.items(), key=lambda t: t[1]["ratio"]): print(f"{k:28s} R1 {v['ratio']:.2f} (obs {v['obs']:.0f} exp {v['exp']:.1f})")
    json.dump(res, open(R / "data/out_r1_all.json", "w"), indent=1)
