"""Pre-registered (NOTES 2026-11-22): extended v4-lite grid fitted on the Rgveda, the single best point scored without refit on Rgveda
held-out lines and on the Paippalada Samhita. -> data/out_vedic_followup.json"""
import sys, json, re, pathlib, itertools, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import v4lite as V, noneu_invariant as NE, key_invariant as KI
from vms.battery_inv import battery_inv, INVU
V.MODES = ["word", "syl", "recut1", "recut2", "recut3", "recut4"]
def vlines(path):
    t = path.read_text(encoding="utf-8", errors="ignore")
    if "# Text" in t: t = t.split("# Text", 1)[1]
    t = re.sub(r"\|\|?\s*[A-Z]+_[\d,.]+", "\n", t); t = re.sub(r"\(\d[\d.]*\)", "\n", t)
    out = []
    for raw in t.splitlines():
        w = [x for x in (NE.norm(y) for y in raw.split()) if x]
        if len(w) >= 2: out.append(w)
    return out
RV = vlines(NE.RAW / "sa_Rgveda-edAufrecht.txt"); PS = vlines(NE.RAW / "sa_paippalAdasaMhitA.txt")
TOP = [c for c, _ in collections.Counter(c for l in RV for w in l for c in w).most_common()]
def pt(P): L, end = V.encipher(RV, P, 0, TOP); st = battery_inv(KI.paginate(L), seed=0); s, ok = V.score(st); return P, s, ok, st, end
def heldscore(lines, P, start):
    hs = []
    for sd in (1, 2, 3):
        L, _ = V.encipher(lines, P, sd, TOP, start=start); hs.append((battery_inv(KI.paginate(L), seed=sd), sum(map(len, L))))
    st = {k: float(np.mean([x[0][k] for x in hs])) for k in INVU}; s, ok = V.score(st); return st, ok, int(np.mean([x[1] for x in hs]))
if __name__ == "__main__":
    print("tokens before chunking: RV", sum(map(len, RV)), "PS", sum(map(len, PS)), flush=True)
    grid = list(itertools.product(V.MODES, (0, .25, .5, .75), (0, .05, .1, .2), (1, 3, 8)))
    with ProcessPoolExecutor(8) as ex: rows = list(ex.map(pt, grid))
    rows.sort(key=lambda r: r[1]); P, s, ok, st, end = rows[0]
    a = heldscore(RV, P, end); b = heldscore(PS, P, 0)
    print(f"{'':30s} " + " ".join(f"{k.split('_')[0]:>7s}" for k in INVU)); print(f"{'VMS':30s} " + " ".join(f"{V.REF[k]:7.3f}" for k in INVU))
    print("top train points:"); [print(f"  {str(r[0]):28s} fit {r[1]:.2f} {len(r[2])}/6") for r in rows[:6]]
    for nm, (st_, ok_, n) in (("(a) Rgveda held-out", a), ("(b) Paippalada", b)):
        print(f"{nm + ' ' + str(len(ok_)) + '/6 (' + str(n) + ')':30s} " + " ".join((f"{st_[k]:7.3f}" + ('' if k in ok_ else '*'))[:8].rjust(8) for k in INVU))
    lead = len(a[1]) >= 5 and len(b[1]) >= 5; print("best point", P, "LEAD" if lead else "no lead")
    json.dump(dict(best=P, train=dict(fit=s, inside=ok, stats=st), rv_held=dict(stats=a[0], inside=a[1], tokens=a[2]), ps=dict(stats=b[0], inside=b[1], tokens=b[2]),
                   lead=lead, top=[dict(P=r[0], fit=r[1], inside=r[2]) for r in rows[:20]]), open(D / "out_vedic_followup.json", "w"), indent=1, default=str)
