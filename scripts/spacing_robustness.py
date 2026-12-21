"""Robustness (advisor, NOTES 2026-11-23): all 12 scorecard measures and line-start ratios with ZL uncertain spaces merged vs split. -> data/out_spacing_robustness.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
from q5_scorecard import m12, KEYS, tolerances, real
from line_start_checks import CLS
from ivtff_parser import RAW_DIR, parse_ivtff
def load(split): return [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt", split_uncertain_space=split) if f.paragraph_words()]
def job(a):
    split, part = a; Z = load(split); fs = {"full": Z, "even": Z[0::2], "odd": Z[1::2]}[part]; return a, m12(real(fs))
def ls_ratios(Z):
    F, S, I = [], [], []
    for f in Z:
        for l in f.loci:
            if l.locus_type == "P" and len(l.words) >= 4 and not l.is_para_start: F.append(l.words[0]); S.append(l.words[1]); I += l.words[2:-1]
    m = lambda X, fn: float(np.mean([fn(w) for w in X]))
    return {k: (m(F, fn) / m(I, fn), m(S, fn) / m(I, fn)) for k, fn in CLS.items()} | {"one_glyph_openers": sum(len(w) == 1 for w in F), "first_share_yd_ch": m(F, CLS["y/d+ch/sh"])}
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex: res = dict(ex.map(job, [(s, p) for s in (True, False) for p in ("full", "even", "odd")]))
    tol = tolerances(res[(True, "full")], res[(True, "even")], res[(True, "odd")]); out = {"tol": tol, "measures": {}, "moved": []}
    for k in KEYS:
        a, b = res[(True, "full")][k], res[(False, "full")][k]; out["measures"][k] = dict(split=a, merged=b, delta=b - a, tol=tol[k])
        if abs(b - a) > tol[k]: out["moved"].append(k)
        print(f"{k:12s} split {a:.4f} merged {b:.4f} delta {b-a:+.4f} tol {tol[k]:.4f} {'MOVED' if abs(b-a) > tol[k] else ''}")
    out["gate_merged"] = all(abs(res[(False, 'even')][k] - res[(False, 'odd')][k]) <= 2 * tol[k] for k in KEYS)
    out["line_start"] = {"split": ls_ratios(load(True)), "merged": ls_ratios(load(False))}
    for nm, d in out["line_start"].items(): print(nm, {k: (tuple(round(x, 2) for x in v) if isinstance(v, tuple) else round(v, 3)) for k, v in d.items()})
    print("moved beyond tolerance:", out["moved"], "| merged even/odd gate:", out["gate_merged"])
    json.dump(out, open(R / "data/out_spacing_robustness.json", "w"), indent=1, default=float)
