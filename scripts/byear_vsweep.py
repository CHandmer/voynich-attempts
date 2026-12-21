"""Post-hoc check (logged in NOTES 2026-11-25): is the by-ear distance to the VMS monotonic in misspelling rate v beyond the grid edge (0.5)?
Fixed lam=3, r=.05, rho=.3 (the modal best setting); words 0-35k, seed 0. -> data/out_byear_vsweep.json. python -I."""
import sys, json, pathlib
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [str(pathlib.Path(__file__).resolve().parent)]
import port_languages as PL
LANGS = ["Italian", "Finnish", "med:gmh", "eb:swhulb"]; VS = [0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]
def job(a):
    k, v = a; ws, _ = PL.load(k); st = PL.byear(ws, (v, 3, 0.05, 0.3), 0, 0); return f"{k}|{v}", dict(st=st, fit=PL.fitscore(st), inside=len(PL.inside(st)))
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex: res = dict(ex.map(job, [(k, v) for k in LANGS for v in VS]))
    for k in LANGS: print(k, " ".join(f"v{v}: fit {res[f'{k}|{v}']['fit']:.1f} in {res[f'{k}|{v}']['inside']} zipf {res[f'{k}|{v}']['st']['S2_zipf']:.3f} S11u {res[f'{k}|{v}']['st']['S11u']:.2f}" for v in VS), flush=True)
    json.dump(res, open(PL.D / "out_byear_vsweep.json", "w"), indent=1)
