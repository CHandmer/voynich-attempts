"""Completes check (1) of robust_checks.py: Bible texts were dropped because invariant_recheck.bible required >= 30k words, above the
dialect token counts. Same references and tolerances (read from out_robust_checks.json). -> data/out_robust_checks_bible.json"""
import sys, json, glob, pathlib, collections
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import invariant_recheck as IR, bible_families as BF
from vms.battery_inv import INVU
def bible(f):
    lang = pathlib.Path(f).stem; its, n = [], 0
    try:
        for v in BF.verses(f):
            w = BF.words(lang, v)
            if w: its.append(w); n += len(w)
            if n >= IR.N: break
    except Exception: return None
    return (f"[Bible] {lang}", "items", its) if n >= 0.9 * IR.N else None
if __name__ == "__main__":
    RC = json.load(open(D / "out_robust_checks.json")); OUT = {}
    for d in ("A", "B"):
        X = RC[f"dialect_{d}"]; IR.N = X["tokens"]; ref, tol = X["ref"], X["tol"]
        with ProcessPoolExecutor(8) as ex:
            jobs = [b for b in ex.map(bible, sorted(glob.glob(str(BF.RAW / "*.xml")))) if b]; out = list(ex.map(IR.job, jobs))
        res = {n: dict(stats=st, inside=[k for k in INVU if abs(st[k] - ref[k]) <= tol[k]]) for n, _, st in out}
        cnt = collections.Counter(len(r["inside"]) for r in res.values()); top = sorted(res.items(), key=lambda x: -len(x[1]["inside"]))[:6]
        print(f"dialect {d}: {len(res)} Bibles; distribution {sorted(cnt.items())}; inside per stat {({k: sum(k in r['inside'] for r in res.values()) for k in INVU})}")
        for n, r in top: print("   ", n, len(r["inside"]), r["inside"])
        OUT[d] = res
    json.dump(OUT, open(D / "out_robust_checks_bible.json", "w"), indent=1)
