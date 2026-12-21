"""Post-hoc checks (advisor) on the part-2 nomenclator lead: (1) distribution of h2/density over 50 slot-table seeds (N2, M=all) for
Italian, Latin, Old Occitan; (2) same tables on a shuffled word stream; (3) type collisions caused by the code. -> data/out_nomenclator_checks.json"""
import sys, json, pathlib, random
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import multilang_stats as M, transform_grid as TG, transform_grid2 as T2
N = TG.N
def one(args):
    lang, seed, shuffle = args; w = C[lang][:N]
    if shuffle: w = w[:]; random.Random(seed).shuffle(w)
    e = T2.N2(w, None, seed, "alpha"); st = M.stats(e)
    return lang, seed, shuffle, dict(h2=st["h2"], h2_over_h1=st["h2_over_h1"], density=st["density"], hapax=st["hapax"], types=st["types"], types_plain=len(set(w)), wlen=st["wlen"])
C = {}
if __name__ == "__main__":
    allc = M.corpora(N); C.update({k: v for k, v in allc.items() if k in ("Italian (Dante)", "Latin (Descartes+Pliny)", "Old Occitan (oci_old)")})
    ref, tol, _ = TG.vms_tol()
    jobs = [(l, s, sh) for l in C for s in range(50) for sh in (False, True)]
    with ProcessPoolExecutor(16) as ex: out = list(ex.map(one, jobs))
    res = {}
    for l in C:
        for sh in (False, True):
            rows = [r for (ll, s, shh, r) in out if ll == l and shh == sh]
            inh2 = np.mean([abs(r["h2"] - ref["h2"]) <= tol["h2"] for r in rows]); ind = np.mean([abs(r["density"] - ref["density"]) <= tol["density"] for r in rows])
            both = np.mean([abs(r["h2"] - ref["h2"]) <= tol["h2"] and abs(r["h2_over_h1"] - ref["h2_over_h1"]) <= tol["h2_over_h1"] and abs(r["density"] - ref["density"]) <= tol["density"] and abs(r["hapax"] - ref["hapax"]) <= tol["hapax"] for r in rows])
            coll = np.mean([1 - r["types"] / r["types_plain"] for r in rows])
            res[f"{l} {'shuffled' if sh else 'text'}"] = dict(h2=[float(np.min([r['h2'] for r in rows])), float(np.median([r['h2'] for r in rows])), float(np.max([r['h2'] for r in rows]))],
                density=[float(np.min([r['density'] for r in rows])), float(np.median([r['density'] for r in rows])), float(np.max([r['density'] for r in rows]))],
                frac_h2_in=float(inh2), frac_density_in=float(ind), frac_quartet=float(both), type_collision=float(coll), wlen_median=float(np.median([r['wlen'] for r in rows])))
            v = res[f"{l} {'shuffled' if sh else 'text'}"]
            print(f"{l:26s} {'shuffled' if sh else 'text    '}  h2 min/med/max {v['h2'][0]:.2f}/{v['h2'][1]:.2f}/{v['h2'][2]:.2f}  dens {v['density'][0]:.2f}/{v['density'][1]:.2f}/{v['density'][2]:.2f}  frac h2-in {inh2:.2f} dens-in {ind:.2f} quartet {both:.2f}  type collisions {coll:.3f}")
    json.dump(res, open(D / "out_nomenclator_checks.json", "w"), indent=1)
