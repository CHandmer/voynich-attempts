"""Pre-registered (NOTES 2026-11-23): prefix-slot information at line start and line end separately, balanced against mid-line words. -> data/out_lp_edges.json"""
import sys, json, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
def edges(name, lines):
    from phase2_slots_retest import fit_mdl_slots, mutual_info_corrected
    L = [l for l in lines if len(l) >= 6]; sm = fit_mdl_slots([w for l in lines for w in l], max_affix=3, n_iter=8, seed=0)
    keep = {k for k, _ in collections.Counter(sm[w][0] for l in L for w in l).most_common(60)}; P = lambda w: sm[w][0] if sm[w][0] in keep else "<R>"
    st = [P(l[0]) for l in L]; en = [P(l[-1]) for l in L]; mid = [P(w) for l in L for w in l[1:-1]]; out = {}
    for tag, e in (("START", st), ("END", en)):
        v = []
        for s in range(5):
            m = random.Random(s).sample(mid, len(e)); x = e + m; y = ["e"] * len(e) + ["m"] * len(m); v.append(mutual_info_corrected(x, y, n_perm=15, seed=s)[0])
        out[tag] = float(np.mean(v))
    out.update(lines=len(L), wpl=float(np.mean([len(l) for l in lines]))); return name, out
def job(a): return edges(*a)
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff
    import verse_lines as VL, genre_wordorder as GW, p3_ruler as P3
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    S = [("VMS ZL", [l.words for f in ZL for l in f.loci if l.locus_type == "P" and l.words]), ("VMS own OCR", [l for v in GW.OWN.values() for l in v])]
    S += [(f"[verse] {k}", VL.lines_of(p, 35000)) for k, p in VL.SRC.items()]
    for f in ("page_seed1_35k", "position_seed1_35k"): S.append((f"[gen] Timm {f}", [l.split() for l in open(D / f"timm_port/{f}.txt") if not l.startswith("#") and l.strip()]))
    P3.setup(); sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF[1::2], P3.OBS, copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0, seed=42)
    S.append(("[gen] Gemini (0.44, 0.9, 1.0)", [l for _, _, ls in sp for l in ls if l]))
    with ProcessPoolExecutor(12) as ex: res = dict(ex.map(job, S))
    for k, v in res.items(): print(f"{k:34s} START {v['START']:.3f}  END {v['END']:.3f}  (lines>=6: {v['lines']}, words/line {v['wpl']:.1f})")
    vs = res["VMS ZL"]["START"]; verse = {k: v for k, v in res.items() if k.startswith("[verse]") and v["lines"] >= 500}
    top = vs > max(v["START"] for v in verse.values()); end_in = min(v["END"] for v in verse.values()) <= res["VMS ZL"]["END"] <= max(v["END"] for v in verse.values())
    print("VMS START above every verse text:", top, "| VMS END inside verse range:", end_in)
    json.dump(dict(rows=res, start_above_all_verse=bool(top), end_inside=bool(end_in)), open(D / "out_lp_edges.json", "w"), indent=1)
