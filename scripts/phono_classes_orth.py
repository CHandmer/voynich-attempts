"""Post hoc (NOTES 2026-11-24): excess on the SPELLINGS of all alphabetic languages (the fair reference for a script), same model and search. -> data/out_phono_classes_orth.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import phono_classes as P, phonotactics as PH
def job(a):
    f, fam, W = a; lx = PH.lexicon(f); r = P.excess([x for x, y in lx], W); return f[:3], fam, r["excess"]
if __name__ == "__main__":
    o = json.load(open(R / "data/out_phono_classes.json")); langs = o["part1"]["langs"]
    pick = {l.split("\t")[0][:3]: l.rstrip("\n").split("\t") for l in open(PH.WP / "pick.txt")}
    good = [x for x in langs if x["coverage"] >= 0.95 and pick[x["iso"]][3].split(" / ")[0] in PH.ALPHA]
    with ProcessPoolExecutor(6) as ex: L = list(ex.map(P.job_lang, [pick[x["iso"]] for x in langs]))
    jobs = [(pick[x["iso"]][0], x["family"], P.model(L, exclude=x["family"])) for x in good]
    with ProcessPoolExecutor(6) as ex: res = list(ex.map(job, jobs))
    ex_ = np.array([r[2] for r in res]); vms = {k: r["excess"] for k, r in o["part2"]["fits"]["vms"].items()}
    out = dict(n=len(res), pct=dict(zip(["p5", "p25", "p50", "p75", "p95"], np.percentile(ex_, [5, 25, 50, 75, 95]).tolist())), lowest=sorted(res, key=lambda r: r[2])[:8],
               vms={k: dict(excess=v, pct=float((ex_ < v).mean())) for k, v in vms.items()})
    print(json.dumps(out, indent=1)); json.dump(dict(out, all=res), open(R / "data/out_phono_classes_orth.json", "w"), indent=1)
