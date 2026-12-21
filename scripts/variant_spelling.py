"""Pre-registered (NOTES 2026-11-22): frequency-scaled reusable variant spelling + nulls on own-line plaintext; controls gate against a
planted Dalimil target first, then the VMS. -> data/out_variant_spelling.json"""
import sys, json, random, pathlib, itertools, collections, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery_inv import battery_inv, INVU
import key_invariant as KI, verse_lines as VL, ga_scheme as GS, noneu_invariant as NE, genre_wordorder as GW
REC = json.load(open(D / "out_invariant_recheck.json")); TOL = REC["tol"]; N = 34985
GRID = list(itertools.product((0, .1, .2, .35, .5), (1, 2, 3), (0, .05, .1, .2), (1, 3, 8)))
def make_writer(lines_all, lam):
    c = collections.Counter(w for l in lines_all for w in l); al = sorted(set("".join(c))); cache = {}
    def variants(w):
        if w not in cache:
            rng = random.Random(zlib.crc32(w.encode()) * 7 + int(lam)); k = max(1, int(round(lam * np.log1p(c.get(w, 1))))); vs = []
            for _ in range(k):
                i = rng.randrange(len(w) + 1); op = rng.random()
                if op < 0.4 and i < len(w): x = w[:i] + rng.choice(al) + w[i + 1:]
                elif op < 0.7 and len(w) > 2 and i < len(w): x = w[:i] + w[i + 1:]
                else: x = w[:i] + rng.choice(al) + w[i:]
                vs.append(x)
            cache[w] = vs
        return cache[w]
    return variants
def write(lines, P, seed, start, variants):
    v, lam, r, z = P; rng = random.Random(seed); nw = [1 / (k + 1) for k in range(z)]; out, n, i = [], 0, start
    while i < len(lines) and n < N:
        toks = []
        for w in lines[i]:
            if rng.random() < r: toks.append(f"#N{rng.choices(range(z), nw)[0]}")
            toks.append(rng.choice(variants(w)) if rng.random() < v else w)
        toks = toks[:N - n]
        if toks: out.append(toks); n += len(toks)
        i += 1
    return out, i
def score(st, ref): d = {k: abs(st[k] - ref[k]) / TOL[k] for k in INVU}; return sum(min(x, 5) for x in d.values()), [k for k, x in d.items() if x <= 1]
def fit(a):
    name, lines, ref = a; best = None; W = {lam: make_writer(lines, lam) for lam in (1, 2, 3)}
    for P in GRID:
        L, end = write(lines, P, 0, 0, W[P[1]]); st = battery_inv(KI.paginate(L), seed=0); s, ok = score(st, ref)
        if best is None or s < best[1]: best = (P, s, ok, end)
    P, s, ok, end = best; S = []
    for sd in (1, 2, 3):
        L, _ = write(lines, P, sd, end, W[P[1]]); S.append((battery_inv(KI.paginate(L), seed=sd), sum(map(len, L))))
    st = {k: float(np.mean([x[0][k] for x in S])) for k in INVU}; hs, hok = score(st, ref)
    return dict(text=name, best=P, train_in=ok, held_stats=st, held_in=hok, held_tokens=int(np.mean([x[1] for x in S])))
def show(res, ref, title):
    print(f"\n== {title}"); print(f"{'reference':52s} " + " ".join(f"{ref[k]:7.3f}" for k in INVU))
    for r in sorted(res, key=lambda r: -len(r["held_in"])):
        st = r["held_stats"]; print(f"{r['text'][:24]:24s} {str(r['best']):22s} {len(r['train_in'])}/6 -> {len(r['held_in'])}/6 " + " ".join((f"{st[k]:7.3f}" + ('' if k in r['held_in'] else '*'))[:8].rjust(8) for k in INVU) + ("" if r["held_tokens"] >= 30000 else " (short)"))
if __name__ == "__main__":
    vl = {k: [l for l in (GS.clean(x) for x in VL.lines_of(p, 200000)) if len(l) >= 3] for k, p in VL.SRC.items()}
    dal = vl["Dalimil (ces_old)"]; Wd = make_writer(dal, 2); T, _ = write(dal, (.35, 2, .1, 3), 99, 0, Wd); tgt = battery_inv(KI.paginate(T), seed=99)
    with ProcessPoolExecutor(3) as ex: ctrl = list(ex.map(fit, [(k, vl[k], tgt) for k in ("Dante (it)", "Chaucer (enm)", "Wolfram (gmh)")]))
    show(ctrl, tgt, "CONTROLS: fit to planted Dalimil target (v .35, lam 2, r .1, z 3)")
    valid = sum(len(r["held_in"]) >= 5 for r in ctrl) >= 2; print("controls gate:", "VALID" if valid else "FAILED -> VMS run void"); OUT = dict(target=tgt, controls=ctrl, valid=valid)
    src = [(k, ls) for k, ls in vl.items() if sum(map(len, ls)) >= 50000]
    src.append(("Sanskrit Rgveda", NE.sanskrit_lines(NE.RAW / "sa_Rgveda-edAufrecht.txt")))
    _, heb = NE.plain(NE.MED / "heb_med.txt"); pg = GW.wrap(heb, 0); src.append(("Hebrew medieval", [l for k in sorted(pg, key=lambda x: int(x[1:])) for l in pg[k]]))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(fit, [(k, ls, REC["ref"]) for k, ls in src]))
    show(res, REC["ref"], "VMS run" + ("" if valid else " (VOID: controls failed; not interpreted)"))
    OUT["vms"] = res; OUT["lead"] = [r["text"] for r in res if len(r["held_in"]) >= 5] if valid else []
    print("leads:", OUT["lead"]); json.dump(OUT, open(D / "out_variant_spelling.json", "w"), indent=1, default=float)
