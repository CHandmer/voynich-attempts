"""Advisor checks (NOTES 2026-11-22) on the variant-spelling v2 best points: (1) do they hit S10/S12u by the VMS's mechanism (S10 real vs
within-line shuffle; share of adjacent repeats and same-line identical pairs carried by the top-8 types)? (2) per-dialect rescore, no refit.
-> data/out_variant_mechanism.json"""
import sys, json, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import variant_spelling as VS, variant_spelling_v2 as V2, verse_lines as VL, ga_scheme as GS, noneu_invariant as NE, genre_wordorder as GW, key_invariant as KI
from vms.battery_inv import battery_inv, INVU
from genre_wordorder import OWN
def mech(lines, seed=0):
    rng = random.Random(seed); pairs = [(a, b) for l in lines for a, b in zip(l, l[1:])]; rep = [a for a, b in pairs if a == b]; s10 = len(rep) / len(pairs)
    sh = []
    for _ in range(5):
        L = [rng.sample(l, len(l)) for l in lines]; p = [(a, b) for l in L for a, b in zip(l, l[1:])]; sh.append(sum(a == b for a, b in p) / len(p))
    same = collections.Counter()
    for l in lines:
        c = collections.Counter(l)
        for w, n in c.items():
            if n > 1: same[w] += n * (n - 1) // 2
    cr = collections.Counter(rep); top8r = sum(n for _, n in cr.most_common(8)) / max(1, len(rep)); top8s = sum(n for _, n in same.most_common(8)) / max(1, sum(same.values()))
    return dict(S10=s10, S10_shuffled=float(np.mean(sh)), ratio=s10 / max(np.mean(sh), 1e-9), top8_adjacent_share=top8r, top8_sameline_share=top8s, n_adjacent=len(rep),
                top_adjacent=cr.most_common(5))
if __name__ == "__main__":
    vl = {k: [l for l in (GS.clean(x) for x in VL.lines_of(p, 200000)) if len(l) >= 3] for k, p in VL.SRC.items()}
    _, heb = NE.plain(NE.MED / "heb_med.txt"); pg = GW.wrap(heb, 0); hebl = [l for k in sorted(pg, key=lambda x: int(x[1:])) for l in pg[k]]
    V = json.load(open(D / "out_variant_spelling_v2.json")); best = {r["text"]: tuple(r["best"]) for r in V["vms"]}
    RC = json.load(open(D / "out_robust_checks.json")); OUT = {}
    vms_lines = [l for v in OWN.values() for l in v]; OUT["VMS own OCR"] = dict(mech=mech(vms_lines))
    for d in ("A", "B"): OUT[f"VMS {d}"] = dict(mech=mech([l for k in RC[f"dialect_{d}"]["pages"] for l in OWN[k]]))
    for name, lines in (("Hebrew medieval", hebl), ("Dante (it)", vl["Dante (it)"])):
        P = best[name]; Wr = VS.make_writer(lines, P[1]); _, end = V2.write(lines, P, 0, 0, Wr); H, _ = V2.write(lines, P, 1, end, Wr)
        r = dict(P=P, mech=mech(H))
        for d in ("A", "B"):
            X = RC[f"dialect_{d}"]; n = X["tokens"]; sub, c = [], 0
            for l in H:
                if c >= n: break
                sub.append(l[:n - c]); c += len(sub[-1])
            st = battery_inv(KI.paginate(sub), seed=1); ok = [k for k in INVU if abs(st[k] - X["ref"][k]) <= X["tol"][k]]; r[f"dialect_{d}"] = dict(stats=st, inside=ok)
        OUT[name] = r
    for k, v in OUT.items():
        m = v["mech"]; line = f"{k:18s} S10 {m['S10']:.4f} shuffled {m['S10_shuffled']:.4f} ratio {m['ratio']:.2f} | top-8 share adjacent {m['top8_adjacent_share']:.2f} same-line {m['top8_sameline_share']:.2f} | top adjacent {m['top_adjacent'][:3]}"
        print(line)
        for d in ("A", "B"):
            if f"dialect_{d}" in v: x = v[f"dialect_{d}"]; print(f"     vs dialect {d}: {len(x['inside'])}/6 {x['inside']}  " + " ".join(f"{x['stats'][kk]:.3f}" for kk in INVU))
    json.dump(OUT, open(D / "out_variant_mechanism.json", "w"), indent=1, default=float)
