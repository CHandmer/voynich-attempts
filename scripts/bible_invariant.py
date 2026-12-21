"""Pre-registered (NOTES 2026-11-22): six word-identity statistics across every Bible-roster language (genre fixed), wrapped at VMS line/page
lengths. -> data/out_bible_invariant.json"""
import sys, json, glob, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery
import bible_families as BF, genre_wordorder as GW, key_invariant as KI
def job(f):
    lang = pathlib.Path(f).stem
    try:
        its, n = [], 0
        for v in BF.verses(f):
            w = BF.words(lang, v)
            if w: its.append(w); n += len(w)
            if n >= 35000: break
    except Exception as e: return lang, None, str(e)
    if n < 20000: return lang, None, "short"
    rs = [battery(GW.wrap(its, s), seed=s) for s in range(3)]
    return lang, {k: float(np.nanmean([r[k] for r in rs])) for k in KI.INV}, n
if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(job, sorted(glob.glob(str(BF.RAW / "*.xml")))))
    REF, TOL = KI.REF, KI.TOL; res = {}; skip = [(l, e) for l, s, e in out if s is None]
    for lang, st, n in out:
        if st is None: continue
        ok = [k for k in KI.INV if abs(st[k] - REF[k]) <= TOL[k]]
        res[lang] = dict(stats=st, inside=ok, words=n, dist=sum(min(abs(st[k] - REF[k]) / TOL[k], 5) for k in KI.INV))
    rk = sorted(res.items(), key=lambda x: (-len(x[1]["inside"]), x[1]["dist"]))
    print(f"{len(res)} languages scored; skipped {len(skip)}")
    print(f"{'lang':22s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in KI.INV) + "  in")
    print(f"{'VMS':22s} " + " ".join(f"{REF[k]:7.3f}" for k in KI.INV))
    for lang, r in rk[:20]:
        st = r["stats"]; print(f"{lang[:22]:22s} " + " ".join((f"{st[k]:7.3f}" + ('' if k in r['inside'] else '*'))[:8].rjust(8) for k in KI.INV) + f"  {len(r['inside'])}/6")
    print("score distribution:", sorted(collections.Counter(len(r["inside"]) for r in res.values()).items()))
    print("languages inside, per statistic:", {k: sum(k in r["inside"] for r in res.values()) for k in KI.INV})
    for k in ("S10_redup", "S12_sameline_ratio", "S9_top50_mi"):
        top = sorted(res.items(), key=lambda x: -x[1]["stats"][k] if k != "S9_top50_mi" else x[1]["stats"][k])[:5]
        print(f"most VMS-ward on {k}:", [(l, round(r['stats'][k], 4)) for l, r in top])
    json.dump(dict(ref=REF, tol=TOL, langs=res, skipped=skip), open(D / "out_bible_invariant.json", "w"), indent=1)
