"""Amendment v2 (NOTES 2026-11-22, post-registration): variant spelling + null RUNS (rho). Same protocol and gate. -> data/out_variant_spelling_v2.json"""
import sys, json, random, pathlib, itertools
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import variant_spelling as VS, verse_lines as VL, ga_scheme as GS, noneu_invariant as NE, genre_wordorder as GW, key_invariant as KI
from vms.battery_inv import battery_inv
VS.GRID = list(itertools.product((0, .1, .2, .35, .5), (1, 2, 3), (0, .05, .1, .2), (1, 3, 8), (0, .3, .6)))
def write(lines, P, seed, start, variants):
    v, lam, r, z, rho = P; rng = random.Random(seed); nw = [1 / (k + 1) for k in range(z)]; out, n, i = [], 0, start
    while i < len(lines) and n < VS.N:
        toks = []
        for w in lines[i]:
            if rng.random() < r:
                toks.append(f"#N{rng.choices(range(z), nw)[0]}")
                while rng.random() < rho: toks.append(f"#N{rng.choices(range(z), nw)[0]}")
            toks.append(rng.choice(variants(w)) if rng.random() < v else w)
        toks = toks[:VS.N - n]
        if toks: out.append(toks); n += len(toks)
        i += 1
    return out, i
VS.write = write
if __name__ == "__main__":
    vl = {k: [l for l in (GS.clean(x) for x in VL.lines_of(p, 200000)) if len(l) >= 3] for k, p in VL.SRC.items()}
    dal = vl["Dalimil (ces_old)"]; T, _ = write(dal, (.35, 2, .1, 3, .3), 99, 0, VS.make_writer(dal, 2)); tgt = battery_inv(KI.paginate(T), seed=99)
    with ProcessPoolExecutor(3) as ex: ctrl = list(ex.map(VS.fit, [(k, vl[k], tgt) for k in ("Dante (it)", "Chaucer (enm)", "Wolfram (gmh)")]))
    VS.show(ctrl, tgt, "CONTROLS v2: planted Dalimil target (v .35, lam 2, r .1, z 3, rho .3)")
    valid = sum(len(r["held_in"]) >= 5 for r in ctrl) >= 2; print("controls gate:", "VALID" if valid else "FAILED"); OUT = dict(target=tgt, controls=ctrl, valid=valid)
    src = [(k, ls) for k, ls in vl.items() if sum(map(len, ls)) >= 50000]
    src.append(("Sanskrit Rgveda", NE.sanskrit_lines(NE.RAW / "sa_Rgveda-edAufrecht.txt")))
    _, heb = NE.plain(NE.MED / "heb_med.txt"); pg = GW.wrap(heb, 0); src.append(("Hebrew medieval", [l for k in sorted(pg, key=lambda x: int(x[1:])) for l in pg[k]]))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(VS.fit, [(k, ls, VS.REC["ref"]) for k, ls in src]))
    VS.show(res, VS.REC["ref"], "VMS run v2" + ("" if valid else " (VOID)"))
    OUT["vms"] = res; OUT["lead"] = [r["text"] for r in res if len(r["held_in"]) >= 5] if valid else []
    print("leads:", OUT["lead"]); json.dump(OUT, open(D / "out_variant_spelling_v2.json", "w"), indent=1, default=float)
