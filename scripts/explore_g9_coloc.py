"""EXPLORATORY (2026-11-21): does G9 (best page-vocabulary model, independent Dirichlet word weights per page) reproduce the page look-alike
clustering E(1) and negative z(>=3)? Prediction before running: E(1) about 0, because its page weights are independent across words. -> data/out_g9_coloc.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import g9_model as G9, shootout as SH, shuffle_c_variants as SV, colocality as CL
OUT = {}
keys = list(SV.pages)
for seed in (0, 1):
    corp = G9.gen(seed)
    for lab in ("A", "B"):
        pg = [[w for l in ls for w in l] for k, (spl, ls) in zip(keys, corp) if SH.LANG.get(k) == lab]
        OUT[f"G9 s{seed} {lab}"] = CL.analyse(CL.enc_pages(pg), f"G9 seed {seed}, Currier {lab}")
for lab in ("A", "B"):
    pg = [[w for l, _ in ls for w in l] for k, ls in SV.pages.items() if SH.LANG.get(k) == lab]
    OUT[f"ZL {lab}"] = CL.analyse(CL.enc_pages(pg), f"ZL real (same pages), {lab}")
json.dump(OUT, open(R / "data/out_g9_coloc.json", "w"), indent=1)
