"""Pre-registered (NOTES 2026-11-23): line-position information (Gemini's LP_P/LP_S) in real-line texts vs margin-wrapped prose vs the VMS. -> data/out_line_units.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
def lp(pages):
    from phase2_slots_retest import fit_mdl_slots, evaluate_mdl_slot_channels
    words = [w for _, _, ls in pages for l in ls for w in l]; sm = fit_mdl_slots(words, max_affix=3, n_iter=8, seed=0); sc = evaluate_mdl_slot_channels(pages, sm, seed=0)
    return float(sc["I_P_linepos"]), float(sc["I_S_linepos"]), len(words)
def as_pages(d): return [(k, "x", v) for k, v in d.items()]
def job(a):
    name, kind, L = a
    import noneu_invariant as NE, key_invariant as KI, genre_wordorder as GW
    k, L, n = NE.cap(kind, L); pg = KI.paginate(L) if k == "lines" else GW.wrap(L, 0)
    return name, k, lp(as_pages(pg))
if __name__ == "__main__":
    import noneu_invariant as NE, genre_wordorder as GW, freq_align as F
    S = [s for s in NE.sources() if ("Sanskrit" in s[0]) or ("[cedict]" in s[0] and ("Tang" in s[0] or "Bencao" in s[0] or "Shanghan" in s[0])) or s[0] in ("Arabic Ibn Khaldun", "Greek Koine technical", "Hebrew medieval")]
    S = [(n, "items" if "Bencao" in n or "Shanghan" in n else k, L) for n, k, L in S]
    C = F.M.corpora(10 ** 6)
    for key in C:
        if "lat_med_herbal" in key or "(gmh)" in key: S.append((key, "items", F.chunk(F.GS.clean(C[key]))))
    for lang in ("Latin", "Italian", "German", "English"): S.append((f"Bible {lang}", "items", F.bible_lines(lang)))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, S))
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    zl = lp([(f.folio_id, f.section, [l.words for l in f.loci if l.locus_type == "P" and l.words]) for f in ZL]); own = lp(as_pages(GW.OWN))
    out = {"rows": [dict(name=n, kind=k, LP_P=v[0], LP_S=v[1], tokens=v[2]) for n, k, v in res], "VMS_ZL": zl, "VMS_own": own}
    for r in sorted(out["rows"], key=lambda r: (r["kind"], -r["LP_P"])): print(f"{r['kind']:6s} {r['name'][:55]:55s} LP_P {r['LP_P']:.4f} LP_S {r['LP_S']:.4f} n {r['tokens']}")
    print(f"VMS ZL  LP_P {zl[0]:.4f} LP_S {zl[1]:.4f}\nVMS own LP_P {own[0]:.4f} LP_S {own[1]:.4f}")
    wp = [r for r in out["rows"] if r["kind"] == "items"]; mP, mS = max(r["LP_P"] for r in wp), max(r["LP_S"] for r in wp)
    rl = [r for r in out["rows"] if r["kind"] == "lines"]
    for nm, v in (("ZL", zl), ("own", own)):
        d = v[0] > mP + 0.021 and v[1] > mS + 0.012; out[f"distinct_{nm}"] = d
        print(nm, "wrapped max", round(mP, 4), round(mS, 4), "-> distinct from wrapped prose:", d, "| real-line range LP_P", round(min(r['LP_P'] for r in rl), 4), "-", round(max(r['LP_P'] for r in rl), 4), "LP_S", round(min(r['LP_S'] for r in rl), 4), "-", round(max(r['LP_S'] for r in rl), 4))
    json.dump(out, open(R / "data/out_line_units.json", "w"), indent=1)
