"""Pre-registered (NOTES 2026-11-22): abbreviating (many-to-one) sight-readable keys on real-line plaintext, six word-identity statistics.
-> data/out_abbrev_key.json"""
import sys, json, pathlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery
import key_invariant as KI, verse_lines as VL, genre_wordorder as GW, multilang_stats as M
V = set("aeiouy")
MAPS = {"trunc3": lambda w: w[:3], "trunc4": lambda w: w[:4], "trunc5": lambda w: w[:5],
        "skeleton": lambda w: "".join(c for c in w if c not in V) or w[0], "first2+last": lambda w: w[:2] + w[-1] if len(w) > 3 else w,
        "first+len": lambda w: w[0] + str(len(w))}
def job(a):
    name, mname, kind, payload = a; f = MAPS[mname]
    if kind == "lines": rs = [battery(KI.paginate([[f(w) for w in l] for l in payload]), seed=0)]
    else: rs = [battery(GW.wrap([[f(w) for w in it] for it in payload], s), seed=s) for s in range(2)]
    return name, mname, {n: float(np.nanmean([r[n] for r in rs])) for n in KI.INV}
if __name__ == "__main__":
    src = [(k, "lines", VL.lines_of(p, 35000)) for k, p in VL.SRC.items()]
    C = M.corpora(35000); src.append(("Latin herbal prose", "items", GW.items_of("x", words=C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"], cap=35000)))
    src.append(("Lacnunga", "items", GW.items_of("x", text=(D / "corpora/genre/ang_lacnunga.txt").read_text(encoding="utf-8"), cap=35000)))
    jobs = [(n, m, k, p) for n, k, p in src for m in MAPS]
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(job, jobs))
    REF, TOL = KI.REF, KI.TOL; res = []
    for name, m, st in out:
        ok = [n for n in KI.INV if abs(st[n] - REF[n]) <= TOL[n]]; res.append(dict(text=name, map=m, stats=st, inside=ok))
    res.sort(key=lambda r: -len(r["inside"]))
    print(f"{'text':28s} {'map':12s} " + " ".join(f"{n.split('_')[0]:>7s}" for n in KI.INV) + "  in")
    print(f"{'VMS':41s} " + " ".join(f"{REF[n]:7.3f}" for n in KI.INV))
    for r in res[:25]:
        print(f"{r['text'][:28]:28s} {r['map']:12s} " + " ".join((f"{r['stats'][n]:7.3f}" + ('' if n in r['inside'] else '*'))[:8].rjust(8) for n in KI.INV) + f"  {len(r['inside'])}/6")
    json.dump(res, open(D / "out_abbrev_key.json", "w"), indent=1)
