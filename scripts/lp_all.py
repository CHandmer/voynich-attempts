"""Pre-registered (NOTES 2026-11-23): LP_P/LP_S on real-line verse, list-like genre texts and tonal Bible verses. -> data/out_lp_all.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
def sources():
    import verse_lines as VL, genre_wordorder as GW, tonal_stripped as TS
    S = [(f"[verse] {k}", "lines", VL.lines_of(p, 35000)) for k, p in VL.SRC.items()]
    D = R / "data"
    for e in json.load(open(D / "corpora/genre/manifest.json")):
        f = D / "corpora/genre" / f"{e['code']}.txt"
        if f.exists(): S.append((f"[{e['genre']}] {e['code']}", "items", GW.items_of(e["code"], text=f.read_text(encoding="utf-8"), cap=35000)))
    for fn in (TS.vietnamese, TS.thai, TS.burmese, TS.hmong, TS.cantonese, TS.mandarin):
        try:
            for nm, (raw, _) in fn().items(): S.append((f"[tonal verses] {nm}", "lines", raw))
        except Exception as ex: print("skip", fn.__name__, ex)
    return S
def job(a):
    name, kind, L = a
    import key_invariant as KI, genre_wordorder as GW, noneu_invariant as NE
    from line_units import lp
    kind, L, n = NE.cap(kind, L)
    P = KI.paginate(L) if kind == "lines" else GW.wrap(L, 0)
    return name, lp([(k, "x", v) for k, v in P.items()])
if __name__ == "__main__":
    S = sources(); print(len(S), "texts", flush=True)
    with ProcessPoolExecutor(12) as ex: res = dict(ex.map(job, S))
    for k, (p, s_, n) in sorted(res.items(), key=lambda t: -t[1][0]): print(f"{k:50s} LP_P {p:.3f} LP_S {s_:.3f} n {n}")
    hit = [k for k, v in res.items() if v[0] >= 0.056]; print("texts >= 0.056:", hit)
    json.dump(dict(rows=res, hits=hit), open(R / "data/out_lp_all.json", "w"), indent=1)
