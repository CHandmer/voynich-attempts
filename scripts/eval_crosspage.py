"""Evaluate G2x on the page-level statistics: co-locality (colocality.analyse), positive tail, rare-word LOPO excess (win 0 and 3). -> data/out_crosspage.json"""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
sys.argv = [a for a in sys.argv if not a.startswith("--win")]
import colocality as CL, gen_crosspage as GX
import explore_b_rare_lopo as LP
OUT = {}
pages = [[w for l in p for w in l] for s in range(2) for p in GX.G2x(s, npages=200)]
E = CL.enc_pages(pages); OUT["coloc_F"] = CL.analyse(E, "G2x co-locality, >=15 tokens"); OUT["coloc_R"] = CL.analyse(E, "G2x co-locality, 5-14 tokens", lo=5, hi=14)
sizes = {0: 3135, 1: 6376, 2: 10723, 3: 1776}; pl = [len(p) for p in pages]
flat = [w for p in CL.enc_pages([[w for l in p for w in l] for p in GX.G2x(7, npages=200)]) for w in p]
for win in (0, 3):
    LP.WIN = win; OUT[f"lopo_win{win}"] = LP.with_null(LP.blocks(flat, sizes, pl), f"G2x rare-word LOPO, window {win}")
json.dump(OUT, open(R / "data/out_crosspage.json", "w"), indent=1)
