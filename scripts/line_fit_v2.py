"""Pre-registered (NOTES 2026-11-23): line-fit v2, within-page correlation between slack and the next line's first-word width. -> data/out_line_fit_v2.json"""
import sys, json, random, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import line_fit as LF
def rz(pages, B=1000, seed=0):
    """pages: list of lists of (slack, need, others). Within-page centred correlation; null permutes 'need' among the page's pairs."""
    pages = [p for p in pages if len(p) >= 3]
    S = [np.array([x[0] for x in p]) for p in pages]; N = [np.array([x[1] for x in p]) for p in pages]
    def r(Nl):
        a = np.concatenate([s - s.mean() for s in S]); b = np.concatenate([n - n.mean() for n in Nl]); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    r0 = r(N); rng = np.random.default_rng(seed); nul = [r([rng.permutation(n) for n in N]) for _ in range(B)]
    return dict(r=r0, z=float((r0 - np.mean(nul)) / np.std(nul)), pairs=int(sum(map(len, pages))), pages=len(pages))
def noisy_wrapped(ws, widths, s, rng, max_pairs=None):
    pages, i, n_p = [], 0, 0
    while i < len(ws):
        W, n = rng.choice(widths); ls = LF.wrap_fixed(ws[i:i + 400], W)[:n]; i += sum(map(len, ls))
        if len(ls) < 6: continue
        ln = [sum(map(len, l)) + len(l) - 1 + rng.gauss(0, s) for l in ls]; M = np.percentile(ln, 90)
        pages.append([(M - ln[k], len(ls[k + 1][0]) + 1, None) for k in range(len(ls) - 1)]); n_p += len(ls) - 1
        if max_pairs and n_p >= max_pairs: break
    return pages
if __name__ == "__main__":
    raw = LF.zl_lines(); PG = json.load(open(D / "ocr_pages.json")); px = {"S": [], "HB": []}; widths = []
    for p in PG:
        if p["drawing_breaks"] != 0: continue
        L = LF.pixel_pairs(p["page"], raw)
        if L is None: continue
        pp = LF.page_pairs_px(L)
        if pp: px["S" if p["illus"] == "S" else "HB"].append(pp)
        if p["illus"] == "S":
            P = [l for l in L if l["P"] and l["ws"]]; nf = [sum(map(len, l["ws"])) + len(l["ws"]) - 1 for l in P if not l["end"]]
            if len(nf) >= 6: widths.append((int(np.percentile(nf, 90)), len(P)))
    out = {"vms": {k: rz(v) for k, v in px.items()}}
    for k, v in out["vms"].items(): print(f"VMS pixel {k}: r {v['r']:+.3f} z {v['z']:+.1f} pairs {v['pairs']}")
    allS = [x for p in px["S"] for x in p]; out["vms_F_S"] = float(np.mean([n <= s for s, n, _ in allS]))
    from ivtff_parser import load_comparison_corpora
    import verse_lines as VL
    C = load_comparison_corpora(min_tokens=20000); out["wrapped"] = {}; out["gate_draws"] = []
    for nm in ["med:lat_med_herbal", "bible:Latin", "genre:eng_simples"]:
        for sd in (0, 1, 2, 3.6):
            pg = noisy_wrapped(C[nm][1][:35000], widths, sd, random.Random(1)); r = rz(pg); out["wrapped"][f"{nm} sd {sd}"] = r
            if sd == 0: r["F"] = float(np.mean([n <= s for p in pg for s, n, _ in p]))
            print(f"[wrapped] {nm} noise {sd}: r {r['r']:+.3f} z {r['z']:+.1f} pairs {r['pairs']}")
    ws = C["bible:Latin"][1]; rng = random.Random(7)
    for d in range(10):
        st = rng.randrange(0, len(ws) - 20000); g = rz(noisy_wrapped(ws[st:st + 20000], widths, 3.6, random.Random(d), max_pairs=702), B=500, seed=d); out["gate_draws"].append(g)
    zs = [g["z"] for g in out["gate_draws"]]; print("gate draws (702 pairs, sd 3.6) z:", [round(z, 1) for z in zs])
    out["verse"] = {}
    for k, pth in VL.SRC.items():
        L = VL.lines_of(pth, 35000); r = rz([LF.page_pairs_glyph(L[j:j + 40]) for j in range(0, len(L), 40)]); out["verse"][k] = r; print(f"[verse] {k}: r {r['r']:+.3f} z {r['z']:+.1f}")
    out["gen"] = {}
    for f in ("page_seed1_35k", "position_seed1_35k"):
        L = [l.split() for l in open(D / f"timm_port/{f}.txt") if not l.startswith("#") and l.strip()]; r = rz([LF.page_pairs_glyph(L[j:j + 29]) for j in range(0, len(L), 29)]); out["gen"][f] = r; print(f"[gen] Timm {f}: r {r['r']:+.3f} z {r['z']:+.1f}")
    gate = sum(z >= 3 for z in zs) >= 9 and all(abs(v["z"]) < 3 for v in out["verse"].values())
    z = out["vms"]["S"]["z"]; call = "VOID" if not gate else ("look-ahead wrapping detected" if z >= 3 else "no look-ahead wrapping" if z > -3 else "anomaly (negative)")
    out.update(gate=bool(gate), call=call); print("GATE", gate, "CALL", call, "| VMS S fill F", round(out["vms_F_S"], 3))
    json.dump(out, open(D / "out_line_fit_v2.json", "w"), indent=1)
