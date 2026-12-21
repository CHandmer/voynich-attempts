"""Pre-registered (NOTES 2026-11-22): GA v4-lite. Chunking x homophones x nulls on plaintext kept in its own lines; six word-identity
statistics on cipher tokens; fit on first 35k tokens, held-out on the next. -> data/out_v4lite.json"""
import sys, json, random, pathlib, itertools, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import key_invariant as KI, verse_lines as VL, ga_scheme as GS, recut_key as RK
REC = json.load(open(D / "out_invariant_recheck.json")); REF, TOL = REC["ref"], REC["tol"]
N = 34985
MODES = ["word", "syl", "bi", "tri", "recut2", "recut3"]
def chunk_line(l, mode, top):
    if mode.startswith("recut"): return RK.recut(l, set(top[:int(mode[-1])]))
    return [c for w in l for c in GS.chunks(w, mode)]
def encipher(lines, P, seed, top, start=0):
    mode, h, r, z = P; rng = random.Random(seed); hom = {}; nw = [1 / (k + 1) for k in range(z)]; out, n, i = [], 0, start
    while i < len(lines) and n < N:
        toks = []
        for c in chunk_line(lines[i], mode, top):
            if rng.random() < r: toks.append(f"#N{rng.choices(range(z), nw)[0]}")
            if c not in hom: hom[c] = rng.random() < h
            toks.append(c + ("'" if hom[c] and rng.random() < 0.5 else ""))
        toks = toks[:N - n]
        if toks: out.append(toks); n += len(toks)
        i += 1
    return out, i
def score(st): d = {k: abs(st[k] - REF[k]) / TOL[k] for k in INVU}; return sum(min(v, 5) for v in d.values()), [k for k, v in d.items() if v <= 1]
def fit_text(a):
    name, lines = a
    f = collections.Counter(c for l in lines for w in l for c in w); top = [c for c, _ in f.most_common()]
    best = None; rows = []
    for P in itertools.product(MODES, (0, .1, .25, .5), (0, .05, .1, .2), (1, 3, 8)):
        L, end = encipher(lines, P, 0, top); st = battery_inv(KI.paginate(L), seed=0); s, ok = score(st); rows.append((P, s, len(ok)))
        if best is None or s < best[1]: best = (P, s, ok, st, end)
    P, s, ok, st, end = best; hs = []
    for sd in (1, 2, 3):
        L, _ = encipher(lines, P, sd, top, start=end); hs.append((battery_inv(KI.paginate(L), seed=sd), sum(map(len, L))))
    hst = {k: float(np.mean([x[0][k] for x in hs])) for k in INVU}; hsco, hok = score(hst)
    return dict(text=name, best=P, train_fit=s, train_in=ok, train_stats=st, held_stats=hst, held_in=hok, held_tokens=int(np.mean([x[1] for x in hs])),
                n_train_ge4=sum(r[2] >= 4 for r in rows), n_train_ge5=sum(r[2] >= 5 for r in rows))
if __name__ == "__main__":
    src = [(k, [GS.clean(l) for l in VL.lines_of(p, 200000)]) for k, p in VL.SRC.items()]
    src = [(k, [l for l in ls if len(l) >= 3]) for k, ls in src]; src = [(k, ls) for k, ls in src if sum(map(len, ls)) >= 50000]
    with ProcessPoolExecutor(7) as ex: res = list(ex.map(fit_text, src))
    print(f"{'text':26s} {'best (mode,h,r,z)':26s} train held(tokens) " + " ".join(f"{k.split('_')[0]:>7s}" for k in INVU) + "  train>=5 pts")
    print(f"{'VMS':63s} " + " ".join(f"{REF[k]:7.3f}" for k in INVU))
    for r in sorted(res, key=lambda r: -len(r["held_in"])):
        st = r["held_stats"]; flag = "" if r["held_tokens"] >= 30000 else " (short held-out)"
        print(f"{r['text'][:26]:26s} {str(r['best']):26s} {len(r['train_in'])}/6  {len(r['held_in'])}/6 ({r['held_tokens']}) " + " ".join((f"{st[k]:7.3f}" + ('' if k in r['held_in'] else '*'))[:8].rjust(8) for k in INVU) + f"  {r['n_train_ge5']}{flag}")
    json.dump(res, open(D / "out_v4lite.json", "w"), indent=1, default=str)
