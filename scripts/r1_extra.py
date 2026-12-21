"""Owed (advisor 2026-11-23): edge-fixed R1 on the tonal, Sanskrit, Chinese and other non-European texts named on the dashboard. -> data/out_r1_extra.json"""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
def tonal():
    import tonal_stripped as TS
    out = []
    for f in (TS.vietnamese, TS.thai, TS.lao, TS.burmese, TS.hmong, TS.cantonese, TS.mandarin):
        try:
            for nm, (raw, stripped) in f().items(): out.append((nm + " [tones kept]", "lines", raw)); out.append((nm + " [tones stripped]", "lines", stripped))
        except Exception as e: print("skip", f.__name__, e)
    return out
def noneu():
    import noneu_invariant as NE
    return NE.sources()
def job(a):
    name, kind, L = a
    import noneu_invariant as NE, key_invariant as KI, genre_wordorder as GW
    from self_follow_v2 import analyse
    kind, L, n = NE.cap(kind, L)
    ls = [l for p in (KI.paginate(L).values() if kind == "lines" else GW.wrap(L, 0).values()) for l in p]
    return name, n, analyse((name, ls))["lag1"]["overall"]
if __name__ == "__main__":
    S = tonal() + noneu(); print(len(S), "texts", flush=True)
    with ProcessPoolExecutor(12) as ex: res = list(ex.map(job, S))
    out = {}
    for name, n, o in sorted(res, key=lambda t: t[2]["ratio"]): out[name] = dict(tokens=n, **o); print(f"{name:52s} tokens {n:6d} R1 {o['ratio']:.2f} (obs {o['obs']:.0f} exp {o['exp']:.1f})")
    json.dump(out, open(R / "data/out_r1_extra.json", "w"), indent=1)
