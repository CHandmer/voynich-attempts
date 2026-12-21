"""Pre-registered (NOTES 2026-11-23, Casey task 3): align the top-100 VMS words to the top-100 Latin words by rank, by distributional
quadratic assignment, and by annealing under a Latin word-bigram model; planted Latin, wrong-language planted and shuffled controls.
-> data/out_freq_align.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
from numba import njit
from scipy.optimize import quadratic_assignment
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import genre_wordorder as GW, bible_families as BF, multilang_stats as M, ga_scheme as GS
from genre_wordorder import OWN
T = 100; UNK, BOS = T, T + 1; NS = T + 2
def chunk(words, seed=0):
    rng = random.Random(seed); out, i = [], 0
    while i < len(words): n = rng.choice(GW.LL); out.append(words[i:i + n]); i += n
    return out
def bible_lines(lang): return [BF.words(lang, v) for v in BF.verses(BF.RAW / f"{lang}.xml")]
def latin_lm():
    L = bible_lines("Latin"); C = M.corpora(10 ** 6); L += chunk(C["Latin (Descartes+Pliny)"][200:])
    top = [w for w, _ in collections.Counter(w for l in L for w in l).most_common(T)]; ix = {w: i for i, w in enumerate(top)}
    N = np.zeros((NS, NS))
    for l in L:
        ids = [BOS] + [ix.get(w, UNK) for w in l] + [BOS]
        for a, b in zip(ids, ids[1:]): N[a, b] += 1
    tot = N.sum(1, keepdims=True); typ = (N > 0).sum(1, keepdims=True); uni = (N.sum(0) + 1) / (N.sum() + NS); lam = tot / (tot + typ)
    P = lam * N / np.maximum(tot, 1) + (1 - lam) * uni[None]; return np.log2(P), top
def passages(lines, n_target, seed=0):
    c = collections.Counter(w for l in lines for w in l); top = [w for w, _ in c.most_common(T)]; ix = {w: i for i, w in enumerate(top)}
    sel = [l for l in lines if len(l) >= 3 and sum(w in ix for w in l) / len(l) >= 0.6]
    if sum(map(len, sel)) < 3000:
        sel = sorted([l for l in lines if len(l) >= 3], key=lambda l: -sum(w in ix for w in l) / len(l))[: int(0.3 * len(lines))]
    out, n = [], 0
    for l in sel:
        out.append(l); n += len(l)
        if n >= n_target: break
    rng = random.Random(seed); idx = list(range(len(out))); rng.shuffle(idx); cut = int(0.8 * len(idx))
    tr = [out[i] for i in sorted(idx[:cut])]; te = [out[i] for i in sorted(idx[cut:])]
    return tr, te, top, ix
def counts(lines, ix):
    N = np.zeros((NS, NS)); n = 0
    for l in lines:
        ids = [BOS] + [ix.get(w, UNK) for w in l] + [BOS]; n += len(l)
        for a, b in zip(ids, ids[1:]): N[a, b] += 1
    return N, n
def full(p): return np.concatenate([p, [UNK, BOS]]).astype(np.int64)
def ll(N, p, lp): q = full(p); return float((N * lp[np.ix_(q, q)]).sum())
@njit(cache=True)
def anneal(N, lp, p, iters, T0, T1, seed):
    np.random.seed(seed); n = N.shape[0]; q = np.empty(n, np.int64)
    for i in range(n - 2): q[i] = p[i]
    q[n - 2] = n - 2; q[n - 1] = n - 1
    cur = 0.0
    for a in range(n):
        for b in range(n): cur += N[a, b] * lp[q[a], q[b]]
    best = cur; bq = q.copy()
    for it in range(iters):
        Tt = T0 * (T1 / T0) ** (it / iters); i = np.random.randint(n - 2); j = np.random.randint(n - 2)
        if i == j: continue
        old = 0.0; new = 0.0
        for k in range(n):
            old += N[i, k] * lp[q[i], q[k]] + N[j, k] * lp[q[j], q[k]] + N[k, i] * lp[q[k], q[i]] + N[k, j] * lp[q[k], q[j]]
        old -= N[i, i] * lp[q[i], q[i]] + N[j, j] * lp[q[j], q[j]] + N[i, j] * lp[q[i], q[j]] + N[j, i] * lp[q[j], q[i]]
        qi = q[i]; q[i] = q[j]; q[j] = qi
        for k in range(n):
            new += N[i, k] * lp[q[i], q[k]] + N[j, k] * lp[q[j], q[k]] + N[k, i] * lp[q[k], q[i]] + N[k, j] * lp[q[k], q[j]]
        new -= N[i, i] * lp[q[i], q[i]] + N[j, j] * lp[q[j], q[j]] + N[i, j] * lp[q[i], q[j]] + N[j, i] * lp[q[j], q[i]]
        d = new - old
        if d >= 0 or np.random.random() < math.exp(d / Tt):
            cur += d
            if cur > best: best = cur; bq[:] = q
        else: qi = q[i]; q[i] = q[j]; q[j] = qi
    return bq[: n - 2]
def solve(tr_lines, ix, lp, seed):
    N, n = counts(tr_lines, ix); A = N[:T, :T]; out = {}
    out["R"] = np.arange(T)
    B = np.exp2(lp[:T, :T]); r = quadratic_assignment(A, B, method="faq", options=dict(maximize=True, rng=seed, P0="randomized" if False else "barycenter"))
    out["D"] = np.asarray(r.col_ind)
    cands = [anneal(N, lp, out[s].copy(), 400000, 2.0 * n / 1000, 0.01, seed * 10 + k) for s in ("R", "D") for k in range(2)]
    out["O"] = max(cands, key=lambda p: ll(N, p, lp)); return out
def run(a):
    name, lines, plain, lp, ltop, n_target, seed = a
    tr, te, top, ix = passages(lines, n_target, seed); maps = solve(tr, ix, lp, seed); Nte, nte = counts(te, ix); res = dict(name=name, n_train=sum(map(len, tr)), n_test=nte)
    for m, p in maps.items():
        res[m] = dict(heldout_ll=ll(Nte, p, lp) / nte)
        if plain is not None:                       # planted: plain[w] = true plaintext word of cipher word w
            hits = tot = 0
            for l in te:
                for w in l:
                    if w in ix: tot += 1; hits += ltop[p[ix[w]]] == plain.get(w)
            res[m]["acc"] = hits / max(tot, 1)
    best = max(maps, key=lambda m: res[m]["heldout_ll"]); p = maps[best]
    res["best"] = best; res["sample"] = [" ".join(ltop[p[ix[w]]] if w in ix else "·" for w in l) for l in te[:6]]; res["source"] = [" ".join(l) for l in te[:6]]
    if plain is not None: res["ceiling"] = float(np.mean([plain.get(w) in ltop for l in te for w in l if w in ix]))
    res["mapping"] = {top[i]: ltop[p[i]] for i in range(T)}
    print(f"{name:34s} " + " ".join(f"{m} {res[m]['heldout_ll']:.3f}" + (f" ({res[m]['acc']:.2f})" if 'acc' in res[m] else "") for m in "RDO") + (f" ceiling {res['ceiling']:.2f}" if plain is not None else ""), flush=True)
    return res
def code(lines, seed):
    """word-for-word cipher: every word type gets a random codeword; returns cipher lines and codeword -> plaintext map."""
    rng = random.Random(seed); ty = sorted({w for l in lines for w in l}); cw = [f"c{i}" for i in range(len(ty))]; rng.shuffle(cw); enc = dict(zip(ty, cw))
    return [[enc[w] for w in l] for l in lines], {c: w for w, c in enc.items()}
def shuf(lines, seed):
    rng = random.Random(seed); out = []
    for l in lines: l = list(l); rng.shuffle(l); out.append(l)
    return out
if __name__ == "__main__":
    lp, ltop = latin_lm(); vms = [l for v in OWN.values() for l in v]
    tr, te, _, _ = passages(vms, 10 ** 9); n_target = sum(map(len, tr)) + sum(map(len, te)); print("VMS passage tokens", n_target)
    C = M.corpora(10 ** 6); herb = chunk(GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"]))
    jobs = [("VMS", vms, None)]
    hc, hp = code(herb, 1); jobs.append(("[planted] Latin herbal", hc, hp))
    for lang in ("Italian", "German"): c, p = code(bible_lines(lang), 2); jobs.append((f"[wrong lang] {lang} Bible", c, p))
    for s in range(5): jobs.append((f"[null] VMS within-line shuffle {s}", shuf(vms, s), None))
    jobs.append(("[null] planted Latin shuffled", shuf(hc, 0), hp))
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(run, [(n, l, p, lp, ltop, n_target, 0) for n, l, p in jobs]))
    R_ = {r["name"]: r for r in res}; v = R_["VMS"]; bestv = max(v[m]["heldout_ll"] for m in "RDO")
    nul = [max(r[m]["heldout_ll"] for m in "RDO") for n, r in R_.items() if n.startswith("[null] VMS")]; z = (bestv - np.mean(nul)) / (np.std(nul, ddof=1) + 1e-12)
    wl = [max(R_[n][m]["heldout_ll"] for m in "RDO") for n in R_ if n.startswith("[wrong lang]")]; pl = R_["[planted] Latin herbal"]
    valid = max(pl[m]["acc"] for m in "RDO") >= 0.5; lead = valid and bestv > max(nul) and z >= 4 and bestv > max(wl)
    summ = dict(valid=valid, planted_best_acc=max(pl[m]["acc"] for m in "RDO"), vms_best=bestv, null_vms=nul, z=float(z), wrong_lang=wl, planted_ll=max(pl[m]["heldout_ll"] for m in "RDO"), lead=lead)
    print("\nSUMMARY", json.dumps(summ, indent=1))
    print("\nPlanted Latin, best mapping, held-out lines (plaintext vs recovered):")
    for s, t in zip(pl["source"][:4], pl["sample"][:4]): print("  TRUE ", " ".join(hp.get(w, "?") for w in s.split())); print("  GOT  ", t)
    print(f"\nVMS, best-scoring mapping ({v['best']}), NOT A READING; held-out lines:")
    for s, t in zip(v["source"], v["sample"]): print("  EVA  ", s); print("  LAT  ", t)
    print("\nVMS top-20 mapping:", list(v["mapping"].items())[:20])
    json.dump(dict(summary=summ, runs=res), open(D / "out_freq_align.json", "w"), indent=1, default=float)
