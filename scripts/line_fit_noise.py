"""POST HOC robustness (NOTES 2026-11-23): calibrate line_fit against measurement noise.
(1) Noise in glyph units: per page, residual of row pixel width / page median px-per-unit vs ZL units (SD over lines).
(2) Wrapped prose (fixed page width) with that noise added to each line's right edge, re-scored.
(3) VMS pixel Q restricted to clear gaps (slack >= need + 3 units' worth). -> data/out_line_fit_noise.json"""
import sys, json, random, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import line_fit as LF
raw = LF.zl_lines(); PG = json.load(open(D / "ocr_pages.json")); res = {}; widths = []; clear = {"S": [], "all": []}; sd = {}
for p in PG:
    if p["drawing_breaks"] != 0: continue
    L = LF.pixel_pairs(p["page"], raw)
    if L is None: continue
    P = [l for l in L if l["P"] and l["ws"]]
    if len(P) < 6: continue
    ppu = np.median([(l["x1"] - l["x0"]) / max(l["units"], 1) for l in P])
    r = [(l["x1"] - l["x0"]) / ppu - l["units"] for l in P]; sd.setdefault(p["illus"], []).append(float(np.std(r)))
    nf = [sum(map(len, l["ws"])) + len(l["ws"]) - 1 for l in P if not l["end"]]
    if len(nf) >= 6: widths.append((int(np.percentile(nf, 90)), len(P)))
    pp = LF.page_pairs_px(L)
    big = [(s, n, o) for s, n, o in pp if s >= 3 * ppu]           # clear gaps: at least 3 glyph units free
    if big: clear["all"].append(big); (clear["S"].append(big) if p["illus"] == "S" else None)
res["noise_sd_units"] = {k: float(np.median(v)) for k, v in sd.items()}; print("per-line width noise (glyph units, median page SD):", res["noise_sd_units"])
print("== VMS pixel, clear gaps only (slack >= 3 units)")
res["clear"] = {k: LF.summarise(f"VMS pixel clear gaps, {k}", v) for k, v in clear.items() if v}
from ivtff_parser import load_comparison_corpora
C = load_comparison_corpora(min_tokens=20000); res["noisy_wrapped"] = []
def noisy_pairs(ls, s, rng):
    ln = [sum(map(len, l)) + len(l) - 1 + rng.gauss(0, s) for l in ls]
    if len(ln) < 6: return []
    M = np.percentile(ln, 90); firsts = [len(l[0]) + 1 for l in ls[1:]]
    return [(M - ln[i], len(ls[i + 1][0]) + 1, firsts[:i] + firsts[i + 1:]) for i in range(len(ls) - 1)]
for s in sorted(set([1.0, 2.0, 3.0] + [round(v, 1) for v in res["noise_sd_units"].values()])):
    for nm in ["med:lat_med_herbal", "bible:Latin", "genre:eng_simples"]:
        rng = random.Random(1); ws = C[nm][1][:35000]; pages, i = [], 0
        while i < len(ws):
            W, n = rng.choice(widths); ls = LF.wrap_fixed(ws[i:i + 400], W)[:n]; i += sum(map(len, ls)); pages.append(noisy_pairs(ls, s, rng))
        r = LF.summarise(f"[wrapped prose + noise sd {s}] {nm}", [p for p in pages if p]); r["sd"] = s; res["noisy_wrapped"].append(r)
json.dump(res, open(D / "out_line_fit_noise.json", "w"), indent=1)
