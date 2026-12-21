"""Pre-registered (NOTES 2026-11-23): length sweep to calibrate the unicity table. Truncate planted texts and run the ledger's own solvers.
-> data/out_unicity_sweep.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
HL_N = [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]; WM_N = [250, 500, 1000, 2000, 4000, 8000, 16000]
def h_init():
    global H, LMp, STREAM
    import homophonic_attack as H_; H = H_
    T, herbal = H.lang_texts(); LMp = H.lm4(H.letters(T["Latin"])); HL = H.letters(herbal); ST = H.vms_streams(); STREAM = {}
    for S in ("S1", "S2"):
        tr, te, M = ST[S]; N = len(tr) + len(te); ptr, pte, xtr, xte = H.plant(np.tile(HL, 1 + N // len(HL)), M, N, 7)
        STREAM[S] = (np.concatenate([ptr, pte]), np.concatenate([xtr, xte]), M)
def h_job(a):
    S, n, off = a
    if "H" not in globals(): h_init()
    s, x, M = STREAM[S]; st = (off * 7919) % (len(s) - n); seg = s[st:st + n].astype(np.int32); tru = x[st:st + n]
    mp = H.solve(seg, M, LMp, 100 + off, 300_000); return dict(kind="homophonic", stream=S, M=int(M), N=n, off=off, acc=float(np.mean(mp[seg] == tru)))
def w_init():
    global F, FS, LP, LTOP, CORP
    import freq_align as F_, freq_search as FS_; F, FS = F_, FS_
    L = F.bible_lines("Latin"); cut = int(0.8 * len(L)); held = L[cut:]; orig = F.bible_lines
    F.bible_lines = lambda lang: L[:cut] if lang == "Latin" else orig(lang); LP, LTOP = F.latin_lm(); F.bible_lines = orig
    C = F.M.corpora(10 ** 6); herb = F.chunk(F.GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"]))
    CORP = {"bible": F.code(held, 3), "herbal": F.code(herb, 1)}
def w_job(a):
    name, n, off, seed = a
    if "F" not in globals(): w_init()
    lines, plain = CORP[name]; st = (off * 1777) % max(1, len(lines) - 2000); seg, k = [], 0
    for l in lines[st:]:
        seg.append(l); k += len(l)
        if k >= n: break
    top = [w for w, _ in collections.Counter(w for l in seg for w in l).most_common(F.T)]
    while len(top) < F.T: top.append(f"__pad{len(top)}")
    ix = {w: i for i, w in enumerate(top)}; N, ntok = F.counts(seg, ix); pri = np.zeros((F.T, F.T))
    q, _ = FS.pt(N, LP, pri, np.geomspace(0.3, 300, 16), 20000, seed); q, v = FS.lap_polish(N, LP, pri, q)
    toks = [w for l in seg for w in l if w in ix]
    acc = float(np.mean([LTOP[q[ix[w]]] == plain.get(w) for w in toks])); ceil = float(np.mean([plain.get(w) in LTOP for w in toks]))
    return dict(kind="wordmap", corpus=name, N=n, n_tokens=ntok, off=off, seed=seed, obj=float(v), acc=acc, ceiling=ceil)
if __name__ == "__main__":
    out = []
    hj = [(S, n, off) for S in ("S1", "S2") for n in HL_N for off in range(4)]
    with ProcessPoolExecutor(8, initializer=h_init) as ex:
        for r in ex.map(h_job, hj): out.append(r); print(r, flush=True)
    wj = [(c, n, off, s) for c in ("bible", "herbal") for n in WM_N + ([26000] if c == "herbal" else []) for off in range(2) for s in range(8)]
    with ProcessPoolExecutor(8, initializer=w_init) as ex: wr = list(ex.map(w_job, wj))
    best = {}
    for r in wr:                       # per (corpus, N, offset): keep the seed with the best objective, as freq_search does
        k = (r["corpus"], r["N"], r["off"])
        if k not in best or r["obj"] > best[k]["obj"]: best[k] = r
    out += list(best.values())
    for k, r in sorted(best.items()): print(r, flush=True)
    summ = {}
    for S, HK in (("S1", 19 * math.log2(26)), ("S2", 80 * math.log2(26))):
        med = {n: float(np.median([r["acc"] for r in out if r["kind"] == "homophonic" and r["stream"] == S and r["N"] == n])) for n in HL_N}
        n50 = next((n for n in HL_N if med[n] >= 0.5), None); Ulo, Uhi = HK / 2.29, HK / 0.94
        summ[S] = dict(median_acc=med, N50=n50, U_pred=[Ulo, Uhi], calibrated=bool(n50 is not None and Ulo / 3 <= n50 <= 3 * Uhi), D_from_sweep=(HK / n50 if n50 else None))
    for c in ("bible", "herbal"):
        ns = WM_N + ([26000] if c == "herbal" else [])
        med = {n: float(np.mean([r["acc"] for r in best.values() if r["corpus"] == c and r["N"] == n])) for n in ns}
        summ[c] = dict(mean_acc=med, N50=next((n for n in ns if med[n] >= 0.5), None))
    h = summ["herbal"]["mean_acc"]; summ["herbal"]["rise_8k_to_26k"] = h[26000] - h[8000]
    summ["herbal"]["reading"] = "model mismatch (plateau)" if (h[26000] - h[8000] < 0.05 and h[26000] < 0.5) else "information-limited or still rising"
    print(json.dumps(summ, indent=1)); json.dump(dict(summary=summ, runs=out), open(D / "out_unicity_sweep.json", "w"), indent=1, default=float)
