"""Pre-registered (NOTES 2026-11-24): held-out end->onset information across VMS, strata, within-line shuffle null, 40 corpora, generators. -> data/out_onset_mi_all.json"""
import sys, json, pathlib, random
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import onset_mi as O, info_ledger as IL
def mi(pg):
    te = O.pairs([p for i, p in enumerate(pg) if i % 7 == 3]); tr = O.pairs([p for i, p in enumerate(pg) if i % 7 != 3])
    a = O.score(tr, te, "none", lambda b: b[:1]); b = O.score(tr, te, "last1", lambda b: b[:1]); return dict(MI=a - b, H=a, n_test=len(te))
def job(name):
    if name.startswith("VMS shuffled"):
        rng = random.Random(int(name.split()[-1])); pg = [(p, s, [(rng.sample(ws, len(ws)), ps, st) for ws, ps, st in ls]) for p, s, ls in IL.get("VMS")]
    elif name in ("VMS A", "VMS B"): pg = [x for x in IL.get("VMS") if x[1].startswith(name[-1] + "|")]
    else: pg = IL.get(name)
    return name, mi(pg)
if __name__ == "__main__":
    from ivtff_parser import load_comparison_corpora
    corp = sorted(load_comparison_corpora(min_tokens=20000))
    names = ["VMS", "VMS A", "VMS B"] + [f"VMS shuffled {s}" for s in range(5)] + ["gen:Timm", "gen:Gemini"] + ["wrap:" + c for c in corp]
    with ProcessPoolExecutor(6) as ex: res = dict(ex.map(job, names))
    nat = {k: v["MI"] for k, v in res.items() if k.startswith("wrap:")}; mx = max(nat, key=nat.get)
    v = dict(natural_max=(mx, nat[mx]), null_max=max(res[f"VMS shuffled {s}"]["MI"] for s in range(5)),
             distinctive=bool(min(res[k]["MI"] for k in ("VMS", "VMS A", "VMS B")) > nat[mx] and max(res[f"VMS shuffled {s}"]["MI"] for s in range(5)) <= 0.02))
    for k, x in sorted(res.items(), key=lambda kv: -kv[1]["MI"]): print(f"{k:32s} {x['MI']:.3f}  (H {x['H']:.2f}, n {x['n_test']})")
    print(v); json.dump(dict(results=res, verdict=v), open(D / "out_onset_mi_all.json", "w"), indent=1)
