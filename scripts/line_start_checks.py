"""Advisor checks (NOTES 2026-11-23) on the line-start ch/sh pattern: sampling null for the frequency match; scope (s/d + a/o); generators; own OCR.
-> data/out_line_start_checks.json"""
import sys, json, random, pathlib, collections
import numpy as np
from scipy.stats import spearmanr
G = "-gemini/collab/gemini"; R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [G, str(R / "scripts"), str(R)]
from ivtff_parser import RAW_DIR, parse_ivtff
CLS = {"ch/sh": lambda w: w[:2] in ("ch", "sh"), "y/d+ch/sh": lambda w: len(w) > 2 and w[0] in "yd" and w[1:3] in ("ch", "sh"),
       "a-": lambda w: w[:1] == "a", "o-": lambda w: w[:1] == "o", "s/d+a": lambda w: len(w) > 1 and w[0] in "sd" and w[1] == "a", "s/d+o": lambda w: len(w) > 1 and w[0] in "sd" and w[1] == "o"}
def split(lines):
    F, S, I = [], [], []
    for l in lines:
        if len(l) >= 4: F.append(l[0]); S.append(l[1]); I += l[2:-1]
    return F, S, I
def ratios(lines):
    F, S, I = split(lines); out = {}
    for k, fn in CLS.items():
        f, s, i = (np.mean([fn(w) for w in X]) for X in (F, S, I)); out[k] = dict(first=float(f), second=float(s), inter=float(i), first_ratio=float(f / i) if i else None, second_ratio=float(s / i) if i else None)
    return out
def tv(a, b):
    sa, sb = sum(a.values()), sum(b.values()); return 0.5 * sum(abs(a[k] / sa - b[k] / sb) for k in set(a) | set(b))
if __name__ == "__main__":
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    zl_np = [l.words for f in ZL for l in f.loci if l.locus_type == "P" and l.words and not l.is_para_start]; zl_all = [l.words for f in ZL for l in f.loci if l.locus_type == "P" and l.words]
    out = {}
    # 1 sampling null
    first = [l[0] for l in zl_np if len(l) >= 3]; inter = [w for l in zl_np if len(l) >= 3 for w in l[1:-1]]
    X = collections.Counter(w[1:] for w in first if CLS["y/d+ch/sh"](w)); I = collections.Counter(w for w in inter if CLS["ch/sh"](w)); n = sum(X.values())
    keys = [k for k, c in I.items() if c >= 10]; pool = [w for w in inter if CLS["ch/sh"](w)]; rng = random.Random(0); tvs, rhos = [], []
    for _ in range(200):
        smp = collections.Counter(rng.sample(pool, n)); rest = I - smp
        tvs.append(tv(smp, rest)); rhos.append(spearmanr([smp[k] for k in keys], [rest[k] for k in keys]).correlation)
    out["sampling_null"] = dict(n=n, tv_obs=tv(X, I), tv_null=[float(np.percentile(tvs, q)) for q in (5, 50, 95)], rho_obs=float(spearmanr([X[k] for k in keys], [I[k] for k in keys]).correlation), rho_null=[float(np.percentile(rhos, q)) for q in (5, 50, 95)])
    print("1 sampling null:", out["sampling_null"])
    # 2 scope + 3 generators + 4 own OCR
    import genre_wordorder as GW, p3_ruler as P3
    P3.setup(); sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, copy_prob=0.44, mutate_prob=0.72, lag1_exact_avoid=0.4, seed=1)
    T = {"VMS ZL (non-para-first)": zl_np, "VMS ZL (all lines)": zl_all, "VMS own OCR": [l for k in sorted(GW.OWN) for l in GW.OWN[k]], "Gemini generator (default)": [l for _, _, ls in sp for l in ls]}
    for f in sorted((R / "data/timm_port").glob("*_35k.txt")):
        if f.stem.endswith(("seed1_35k", "seed7_35k")): T["Timm " + f.stem] = [l.split() for l in open(f) if not l.startswith("#") and l.strip()]
    out["ratios"] = {}
    for nm, ls in T.items():
        r = ratios(ls); out["ratios"][nm] = r
        print(f"{nm:32s}", " | ".join(f"{k}: F {v['first_ratio']:.2f} S {v['second_ratio']:.2f}" if v['first_ratio'] is not None else f"{k}: n/a" for k, v in r.items()))
    json.dump(out, open(R / "data/out_line_start_checks.json", "w"), indent=1)
