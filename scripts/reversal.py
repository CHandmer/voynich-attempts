"""Pre-registered (NOTES 2026-11-24): junction direction test for per-word reversal. -> data/out_reversal.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import onset_mi_all as OA, info_ledger as IL
def rev(pg): return [(p, s, [([w[::-1] for w in ws], ps, st) for ws, ps, st in ls]) for p, s, ls in pg]
def job(name):
    pg = [x for x in IL.get("VMS") if x[1].startswith(name[-1] + "|")] if name in ("VMS A", "VMS B") else IL.get(name)
    return name, dict(fwd=OA.mi(pg)["MI"], rev=OA.mi(rev(pg))["MI"])
if __name__ == "__main__":
    from ivtff_parser import load_comparison_corpora
    names = ["VMS", "VMS A", "VMS B", "gen:Timm"] + ["wrap:" + c for c in sorted(load_comparison_corpora(min_tokens=20000))]
    with ProcessPoolExecutor(6) as ex: res = dict(ex.map(job, names))
    nat = {k: v for k, v in res.items() if k.startswith("wrap:")}; cal = sum(v["fwd"] > v["rev"] for v in nat.values())
    def verdict(v): return "forward" if v["fwd"] >= 2 * v["rev"] else "reversed" if v["rev"] >= 2 * v["fwd"] else "undecided"
    out = dict(results=res, calibration=f"{cal} of {len(nat)}", powered=cal >= 36, verdict={k: verdict(res[k]) for k in ("VMS", "VMS A", "VMS B")})
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["fwd"]): print(f"{k:34s} fwd {v['fwd']:.3f}  rev {v['rev']:.3f}")
    print(json.dumps({k: x for k, x in out.items() if k != "results"})); json.dump(out, open(D / "out_reversal.json", "w"), indent=1)
