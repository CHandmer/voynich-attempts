"""Owed (NOTES 2026-11-23): EDGE (share of LP_P lost when first and last words are trimmed, slot map fixed) on the 9 European verse texts, lines of >= 6 words as for the VMS figure. -> data/out_edge_verse.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
def job(k):
    import verse_lines as VL, key_invariant as KI, line_locate as LL
    from phase2_slots_retest import fit_mdl_slots, evaluate_mdl_slot_channels
    L = VL.lines_of(VL.SRC[k], 35000); out = {}
    for tag, LS in (("all lines", L), ("lines >= 6 words", [l for l in L if len(l) >= 6])):
        P = [(a, "x", v) for a, v in KI.paginate(LS).items()]; sm = fit_mdl_slots([w for _, _, ls in P for l in ls for w in l], max_affix=3, n_iter=8, seed=0)
        a = evaluate_mdl_slot_channels(P, sm, seed=0)["I_P_linepos"]; t = evaluate_mdl_slot_channels(LL.trim(P), sm, seed=0)["I_P_linepos"]
        out[tag] = dict(LP_P=float(a), trimmed=float(t), EDGE=float(1 - t / a) if a else None, lines=len(LS))
    return k, out
if __name__ == "__main__":
    import verse_lines as VL
    with ProcessPoolExecutor(9) as ex: res = dict(ex.map(job, list(VL.SRC)))
    for k, v in res.items(): print(f"{k:28s} " + " | ".join(f"{t}: LP_P {d['LP_P']:.3f} EDGE {d['EDGE']:.2f} ({d['lines']} lines)" for t, d in v.items()))
    json.dump(res, open(R / "data/out_edge_verse.json", "w"), indent=1)
