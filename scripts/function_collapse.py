"""Pre-registered (NOTES 2026-11-22): function-word collapse (top-K words -> M shared signs) +/- variant spelling, own-line plaintext.
Controls gate, VMS run, mechanism check. -> data/out_function_collapse.json"""
import sys, json, random, pathlib, itertools, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import variant_spelling as VS, variant_mechanism as VM, verse_lines as VL, ga_scheme as GS, noneu_invariant as NE, genre_wordorder as GW, key_invariant as KI
from vms.battery_inv import battery_inv, INVU
GRID = list(itertools.product((10, 20, 40, 80), (1, 2, 4, 8), (0, .2, .35), (1, 2)))
def write(lines, P, seed, start, rank, variants):
    K, M, v, lam = P; rng = random.Random(seed); out, n, i = [], 0, start
    sign = {w: f"#F{r % M}" for w, r in rank.items() if r < K}
    while i < len(lines) and n < VS.N:
        toks = [sign[w] if w in sign else (rng.choice(variants(w)) if rng.random() < v else w) for w in lines[i]][:VS.N - n]
        if toks: out.append(toks); n += len(toks)
        i += 1
    return out, i
def fit(a):
    name, lines, ref = a; tr_words = []
    for l in lines:
        tr_words += l
        if len(tr_words) >= VS.N: break
    rank = {w: r for r, (w, _) in enumerate(collections.Counter(tr_words).most_common(100))}
    W = {lam: VS.make_writer(lines, lam) for lam in (1, 2)}; best = None
    for P in GRID:
        L, end = write(lines, P, 0, 0, rank, W[P[3]]); st = battery_inv(KI.paginate(L), seed=0); s, ok = VS.score(st, ref)
        if best is None or s < best[1]: best = (P, s, ok, end)
    P, s, ok, end = best; S = []; Hs = []
    for sd in (1, 2, 3):
        H, _ = write(lines, P, sd, end, rank, W[P[3]]); S.append(battery_inv(KI.paginate(H), seed=sd)); Hs.append(H)
    st = {k: float(np.mean([x[k] for x in S])) for k in INVU}; hs, hok = VS.score(st, ref); m = VM.mech(Hs[0])
    return dict(text=name, best=P, train_in=ok, held_stats=st, held_in=hok, held_tokens=sum(map(len, Hs[0])), mech=m, held_lines=Hs[0])
def show(res, ref, title):
    print(f"\n== {title}"); print(f"{'reference':50s} " + " ".join(f"{ref[k]:7.3f}" for k in INVU))
    for r in sorted(res, key=lambda r: -len(r["held_in"])):
        st = r["held_stats"]; print(f"{r['text'][:24]:24s} {str(r['best']):18s} {len(r['train_in'])}/6 -> {len(r['held_in'])}/6 " + " ".join((f"{st[k]:7.3f}" + ('' if k in r['held_in'] else '*'))[:8].rjust(8) for k in INVU)
              + f"  top8-adj {r['mech']['top8_adjacent_share']:.2f}" + ("" if r["held_tokens"] >= 30000 else " (short)"))
if __name__ == "__main__":
    vl = {k: [l for l in (GS.clean(x) for x in VL.lines_of(p, 200000)) if len(l) >= 3] for k, p in VL.SRC.items()}
    dal = vl["Dalimil (ces_old)"]; rk = {w: r for r, (w, _) in enumerate(collections.Counter(w for l in dal[:6000] for w in l).most_common(100))}
    T, _ = write(dal, (20, 4, .2, 1), 99, 0, rk, VS.make_writer(dal, 1)); tgt = battery_inv(KI.paginate(T), seed=99)
    with ProcessPoolExecutor(3) as ex: ctrl = list(ex.map(fit, [(k, vl[k], tgt) for k in ("Dante (it)", "Chaucer (enm)", "Wolfram (gmh)")]))
    show(ctrl, tgt, "CONTROLS: planted Dalimil target (K 20, M 4, v .2, lam 1)")
    valid = sum(len(r["held_in"]) >= 5 for r in ctrl) >= 2; print("controls gate:", "VALID" if valid else "FAILED -> VMS run void")
    src = [(k, ls) for k, ls in vl.items() if sum(map(len, ls)) >= 50000]
    src.append(("Sanskrit Rgveda", NE.sanskrit_lines(NE.RAW / "sa_Rgveda-edAufrecht.txt")))
    _, heb = NE.plain(NE.MED / "heb_med.txt"); pg = GW.wrap(heb, 0); src.append(("Hebrew medieval", [l for k in sorted(pg, key=lambda x: int(x[1:])) for l in pg[k]]))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(fit, [(k, ls, VS.REC["ref"]) for k, ls in src]))
    show(res, VS.REC["ref"], "VMS run" + ("" if valid else " (VOID: controls failed)"))
    RC = json.load(open(D / "out_robust_checks.json"))
    for r in sorted(res, key=lambda r: -len(r["held_in"]))[:3]:
        for d in ("A", "B"):
            X = RC[f"dialect_{d}"]; n = X["tokens"]; sub, c = [], 0
            for l in r["held_lines"]:
                if c >= n: break
                sub.append(l[:n - c]); c += len(sub[-1])
            st = battery_inv(KI.paginate(sub), seed=1); ok = [k for k in INVU if abs(st[k] - X["ref"][k]) <= X["tol"][k]]; r[f"dialect_{d}"] = dict(stats=st, inside=ok)
            print(f"   {r['text'][:22]:22s} vs dialect {d}: {len(ok)}/6 {ok}")
    lead = [r["text"] for r in res if valid and len(r["held_in"]) >= 5 and r["mech"]["top8_adjacent_share"] <= 0.60]; print("leads:", lead)
    for r in res + ctrl: r.pop("held_lines", None)
    json.dump(dict(target=tgt, controls=ctrl, valid=valid, vms=res, lead=lead), open(D / "out_function_collapse.json", "w"), indent=1, default=float)
