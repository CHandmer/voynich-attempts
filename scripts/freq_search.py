"""Pre-registered (NOTES 2026-11-23, Casey follow-up): search the 100! top-100 word assignment properly.
Objective = Latin word-bigram log-likelihood (all lines, other words UNK) + optional log-rank frequency prior.
Search = parallel tempering (16 replicas) x 8 independent runs, then iterated linear-assignment polishing and exhaustive 2-swap descent.
Search certificate on planted texts: found objective >= objective of the true key (polished). -> data/out_freq_search.json"""
import sys, json, math, random, pathlib, collections, time
import numpy as np
from numba import njit
from scipy.optimize import linear_sum_assignment
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import freq_align as F
T, UNK, BOS, NS = F.T, F.UNK, F.BOS, F.NS
@njit(cache=True)
def obj(N, lp, pri, q):
    s = 0.0
    for a in range(NS):
        for b in range(NS): s += N[a, b] * lp[q[a], q[b]]
    for i in range(T): s += pri[i, q[i]]
    return s
@njit(cache=True)
def dswap(N, lp, pri, q, i, j):
    old = 0.0
    for k in range(NS): old += N[i, k] * lp[q[i], q[k]] + N[j, k] * lp[q[j], q[k]] + N[k, i] * lp[q[k], q[i]] + N[k, j] * lp[q[k], q[j]]
    old -= N[i, i] * lp[q[i], q[i]] + N[j, j] * lp[q[j], q[j]] + N[i, j] * lp[q[i], q[j]] + N[j, i] * lp[q[j], q[i]]
    old += pri[i, q[i]] + pri[j, q[j]]
    t = q[i]; q[i] = q[j]; q[j] = t; new = 0.0
    for k in range(NS): new += N[i, k] * lp[q[i], q[k]] + N[j, k] * lp[q[j], q[k]] + N[k, i] * lp[q[k], q[i]] + N[k, j] * lp[q[k], q[j]]
    new -= N[i, i] * lp[q[i], q[i]] + N[j, j] * lp[q[j], q[j]] + N[i, j] * lp[q[i], q[j]] + N[j, i] * lp[q[j], q[i]]
    new += pri[i, q[i]] + pri[j, q[j]]
    t = q[i]; q[i] = q[j]; q[j] = t
    return new - old
@njit(cache=True)
def pt(N, lp, pri, temps, sweeps, seed):
    np.random.seed(seed); M = temps.shape[0]; Q = np.empty((M, NS), np.int64); E = np.empty(M)
    for m in range(M):
        Q[m, :T] = np.random.permutation(T); Q[m, T] = UNK; Q[m, T + 1] = BOS; E[m] = obj(N, lp, pri, Q[m])
    best = -1e300; bq = Q[0].copy()
    for sw in range(sweeps):
        for m in range(M):
            for it in range(T):
                i = np.random.randint(T); j = np.random.randint(T)
                if i == j: continue
                d = dswap(N, lp, pri, Q[m], i, j)
                if d >= 0 or np.random.random() < math.exp(d / temps[m]):
                    t = Q[m, i]; Q[m, i] = Q[m, j]; Q[m, j] = t; E[m] += d
                    if E[m] > best: best = E[m]; bq[:] = Q[m]
        for m in range(M - 1):                     # replica exchange
            a = (E[m + 1] - E[m]) * (1 / temps[m] - 1 / temps[m + 1])
            if a >= 0 or np.random.random() < math.exp(a):
                tq = Q[m].copy(); Q[m] = Q[m + 1]; Q[m + 1] = tq; te = E[m]; E[m] = E[m + 1]; E[m + 1] = te
    return bq, best
@njit(cache=True)
def twoopt(N, lp, pri, q):
    imp = True
    while imp:
        imp = False
        for i in range(T):
            for j in range(i + 1, T):
                if dswap(N, lp, pri, q, i, j) > 1e-9:
                    t = q[i]; q[i] = q[j]; q[j] = t; imp = True
    return q
def lap_polish(N, lp, pri, q):
    """re-assign all words at once given the others' current images (linearised objective), keep if better; then 2-opt; repeat."""
    q = q.copy(); cur = obj(N, lp, pri, q)
    for _ in range(50):
        G = np.zeros((T, T))
        for j in range(T):
            G[:, j] = N[:T, :] @ lp[j, q] + N[:, :T].T @ lp[q, j] + pri[:, j]
        r, c = linear_sum_assignment(-G); q2 = q.copy(); q2[r] = c; q2 = twoopt(N, lp, pri, q2); v = obj(N, lp, pri, q2)
        if v <= cur + 1e-9: break
        q, cur = q2, v
    return twoopt(N, lp, pri, q), obj(N, lp, pri, twoopt(N, lp, pri, q))
def prior(sig, ranks_c, scale):
    if sig is None: return np.zeros((T, T))
    lr = np.log(np.arange(1, T + 1)); return -scale * (lr[:, None] - lr[None, :]) ** 2 / (2 * sig ** 2)
def search(a):
    N, lp, pri, seed = a
    temps = np.geomspace(0.3, 300, 16); q, b = pt(N, lp, pri, temps, 20000, seed); return lap_polish(N, lp, pri, q)
def true_key(ix, plain, ltop, N, lp, pri):
    """true images where the plaintext word is in Latin top-100; remaining words assigned optimally to leftover Latin words, then polished."""
    lix = {w: i for i, w in enumerate(ltop)}; inv = {i: w for w, i in ix.items()}; q = -np.ones(NS, np.int64); q[T], q[T + 1] = UNK, BOS
    fixed = {}
    for i in range(T):
        j = lix.get(plain.get(inv[i]))
        if j is not None and j not in fixed.values(): fixed[i] = j
    free_i = [i for i in range(T) if i not in fixed]; free_j = [j for j in range(T) if j not in fixed.values()]
    for i, j in fixed.items(): q[i] = j
    for i, j in zip(free_i, free_j): q[i] = j
    return q, fixed
def evaluate(name, lines, plain, lp, ltop, sig, seeds=16, workers=8):
    rng = random.Random(0); idx = list(range(len(lines))); rng.shuffle(idx); cut = int(0.8 * len(idx))
    tr = [lines[i] for i in sorted(idx[:cut])]; te = [lines[i] for i in sorted(idx[cut:])]
    top = [w for w, _ in collections.Counter(w for l in tr for w in l).most_common(T)]; ix = {w: i for i, w in enumerate(top)}
    N, n = F.counts(tr, ix); Nte, nte = F.counts(te, ix); pri = prior(sig, None, n / 1000.0)
    t = time.time()
    with ProcessPoolExecutor(workers) as ex: outs = list(ex.map(search, [(N, lp, pri, s) for s in range(seeds)]))
    vals = [v for _, v in outs]; q = outs[int(np.argmax(vals))][0]; best = max(vals)
    agree = float(np.mean([np.mean(o[0][:T] == q[:T]) for o in outs])); hits = int(sum(v >= best - 1e-6 for v in vals))
    r = dict(name=name, sigma=sig, n_train=n, best_obj=best, runs_reaching_best=hits, mean_agreement=agree, secs=round(time.time() - t),
             heldout_ll=float((Nte * lp[np.ix_(q, q)]).sum() / nte))
    if plain is not None:
        tq, fixed = true_key(ix, plain, ltop, N, lp, pri); tq_obj = obj(N, lp, pri, tq); pq, pobj = lap_polish(N, lp, pri, tq)
        acc = lambda qq: float(np.mean([ltop[qq[ix[w]]] == plain.get(w) for l in te for w in l if w in ix]))
        r.update(true_obj=tq_obj, true_polished_obj=pobj, search_ok=bool(best >= pobj - 1e-6), acc=acc(q), acc_true_polished=acc(pq), ceiling=acc(tq),
                 true_heldout_ll=float((Nte * lp[np.ix_(tq, tq)]).sum() / nte))
    r["sample"] = [(" ".join(l), " ".join(ltop[q[ix[w]]] if w in ix else "·" for w in l)) for l in te[:8]]
    r["mapping"] = {top[i]: ltop[q[i]] for i in range(T)}
    print(f"{name:40s} sig {sig} obj {best:.0f} ({hits}/{seeds} runs reach it, agreement {agree:.2f}) heldout {r['heldout_ll']:.3f}"
          + (f" | true key obj {tq_obj:.0f} polished {pobj:.0f} search_ok {r['search_ok']} acc {r['acc']:.2f} (true-polished {r['acc_true_polished']:.2f}, ceiling {r['ceiling']:.2f})" if plain is not None else "")
          + f" {r['secs']}s", flush=True)
    return r
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    L = F.bible_lines("Latin"); cut = int(0.8 * len(L)); held = L[cut:]; orig = F.bible_lines
    F.bible_lines = lambda lang: L[:cut] if lang == "Latin" else orig(lang)       # Latin model never sees the held-out Bible or the herbal
    lp, ltop = F.latin_lm(); F.bible_lines = orig
    vms = [l for v in F.OWN.values() for l in v]; NT = sum(map(len, vms))
    def size(lines):
        out, n = [], 0
        for l in lines:
            out.append(l); n += len(l)
            if n >= NT: break
        return out
    bc, bp = F.code(size(held), 3)
    C = F.M.corpora(10 ** 6); herb = F.chunk(F.GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"])); hc, hp = F.code(size(herb), 1)
    res = {"tune": [], "main": []}
    if mode in ("tune", "all"):
        for sig in (None, 2.0, 1.0, 0.5): res["tune"].append(evaluate("[tune] planted held-out Latin Bible", bc, bp, lp, ltop, sig))
        json.dump(res, open(D / "out_freq_search_tune.json", "w"), indent=1, default=float)
    if mode == "main":
        sig = json.load(open(D / "out_freq_search_tune.json"))["chosen_sigma"]
        res["main"].append(evaluate("[planted] held-out Latin Bible", bc, bp, lp, ltop, sig))
        res["main"].append(evaluate("[planted] Latin herbal (out of domain)", hc, hp, lp, ltop, sig))
        for lang in ("Italian", "German"):
            c, p = F.code(size(orig(lang)), 2); res["main"].append(evaluate(f"[wrong lang] {lang} Bible", c, p, lp, ltop, sig))
        res["main"].append(evaluate("VMS own OCR", vms, None, lp, ltop, sig))
        for s in range(5): res["main"].append(evaluate(f"[null] VMS within-line shuffle {s}", F.shuf(vms, s), None, lp, ltop, sig))
        res["main"].append(evaluate("[null] planted Bible shuffled", F.shuf(bc, 0), bp, lp, ltop, sig))
        json.dump(res, open(D / "out_freq_search.json", "w"), indent=1, default=float)
