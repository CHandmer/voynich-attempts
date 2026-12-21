"""Registered 2026-12-11 (NOTES, "(a) section-coherence gate"). Can a WRONG word key score as well as the true key on section
(picture-level) coherence? Bag-of-words genre log-odds scorer, CPU. -> reports/section_coherence.json"""
import sys, json, random, math, collections, pathlib, itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import plural_doubling as PD, alpha_numerals as AN
R = HERE.parents[1]; G = R / "data/corpora/genre"; M = R / "data/corpora/medieval"; NTOK = 10000; PAGE = 200; MINC = 10; V = 2000
rd = lambda p: PD.words_of(open(p, encoding="utf-8", errors="replace").read())
def kjv_parts():
    b = PD.words_of(AN.bible("English")); return b[:len(b) // 2], b[len(b) // 2:]
PLANTS = {
    "Latin": dict(bg=lambda: PD.words_of(AN.bible("Latin")), genres={
        "herbal": rd(M / "lat_med_herbal.txt"), "recipe": rd(G / "lat_apicius.txt"), "medical": rd(G / "lat_celsus5.txt"),
        "liturgical": rd(G / "lat_bened.txt") + rd(G / "lat_litany.txt")}),
    "English": dict(bg=lambda: kjv_parts()[1], genres={
        "recipe": rd(G / "enm_cury.txt") + rd(G / "enm_ancient.txt"), "medical": rd(G / "enm_henslow.txt") + rd(G / "eng_plague.txt"),
        "scripture": kjv_parts()[0][:30000]}),
}

def run(lang, cfg, seed=5):
    rng = random.Random(seed); gen = cfg["genres"]; labs = list(gen)
    pages = []   # (label, plaintext tokens)
    ref = {}
    for g in labs:
        toks = gen[g]; body, ref[g] = toks[:NTOK], toks[NTOK:]
        pages += [(g, body[i:i + PAGE]) for i in range(0, len(body) - PAGE + 1, PAGE)]
    rng.shuffle(pages)
    fit = pages[0::2]; held = pages[1::2]
    vocab = sorted({w for _, p in pages for w in p}); ids = list(range(len(vocab))); rng.shuffle(ids)
    enc = dict(zip(vocab, ids)); truth = {v: k for k, v in enc.items()}
    E = lambda P: [(g, [enc[w] for w in p]) for g, p in P]; fitE, heldE = E(fit), E(held)
    bg = collections.Counter(cfg["bg"]() + [w for g in labs for w in ref[g]]); Nb = sum(bg.values()); Vb = len(bg) + 1
    pbg = lambda w: (bg[w] + 0.5) / (Nb + 0.5 * Vb)
    rc = {g: collections.Counter(ref[g]) for g in labs}; rn = {g: sum(rc[g].values()) for g in labs}; K = 200.0
    def r(g, w): return math.log((rc[g][w] + K * pbg(w)) / (rn[g] + K)) - math.log(pbg(w))
    cand = [w for w, _ in (bg + sum(rc.values(), collections.Counter())).most_common(V)]
    Rm = np.array([[r(g, w) for w in cand] for g in labs])   # labels x vocab
    fc = collections.Counter(t for _, p in fitE for t in p); types = [t for t, c in fc.most_common() if c >= MINC]
    def counts(P, labmap):
        n = {t: np.zeros(len(labs)) for t in types}
        for g, p in P:
            for t in p:
                if t in n: n[t][labs.index(labmap[g])] += 1
        return n
    def sc(P, key, labmap):
        per = []
        for g, p in P:
            v = [r(labmap[g], key[t]) for t in p if t in key]; per.append((sum(v), len(v)))
        a = np.array(per, float); m = a[:, 0].sum() / a[:, 1].sum()
        idx = np.random.default_rng(0).integers(0, len(a), (1000, len(a))); bs = a[idx, 0].sum(1) / a[idx, 1].sum(1)
        return m, float(bs.std()), a
    def fitkey(labmap):
        n = counts(fitE, labmap); W = np.array([n[t] @ Rm for t in types])   # types x vocab
        ri, ci = linear_sum_assignment(-W); return {types[i]: cand[j] for i, j in zip(ri, ci)}
    acc = lambda key: sum(key[t] == truth[t] for _, p in heldE for t in p if t in key) / max(1, sum(t in key for _, p in heldE for t in p))
    ident = {g: g for g in labs}
    der = [p for p in itertools.permutations(labs) if all(a != b for a, b in zip(labs, p))][0]; dmap = dict(zip(labs, der))
    tk = {t: truth[t] for t in types}; T = sc(heldE, tk, ident)
    k2 = fitkey(ident); A2 = sc(heldE, k2, ident); k3 = fitkey(dmap); A3 = sc(heldE, k3, dmap)
    d = T[2][:, 0] / np.maximum(1, T[2][:, 1]) - A3[2][:, 0] / np.maximum(1, A3[2][:, 1])
    diff = T[0] - A3[0]; idx = np.random.default_rng(1).integers(0, len(T[2]), (1000, len(T[2])))
    dse = float((T[2][idx, 0].sum(1) / T[2][idx, 1].sum(1) - A3[2][idx, 0].sum(1) / A3[2][idx, 1].sum(1)).std())
    curve = []
    for a in [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]:
        for rep in range(3):
            k = dict(tk)
            for t in rng.sample(types, int(round((1 - a) * len(types)))): k[t] = rng.choice(cand)
            curve.append(dict(acc=round(acc(k), 3), sc=round(sc(heldE, k, ident)[0], 4)))
    res = dict(labels=labs, derangement=dmap, types_mapped=len(types), truth_in_vocab=round(sum(truth[t] in set(cand) for t in types) / len(types), 3),
               truth_sc=[round(T[0], 4), round(T[1], 4)], fitted_true_labels=dict(sc=[round(A2[0], 4), round(A2[1], 4)], held_acc=round(acc(k2), 4)),
               fitted_deranged_labels=dict(sc=[round(A3[0], 4), round(A3[1], 4)], held_acc=round(acc(k3), 4)),
               truth_minus_deranged=[round(diff, 4), round(dse, 4)], verifies=bool(diff >= 3 * dse), curve=curve)
    print(lang, {k: v for k, v in res.items() if k != "curve"}, flush=True); print(lang, "curve", [(c["acc"], c["sc"]) for c in curve], flush=True)
    return res

if __name__ == "__main__":
    out = {lang: run(lang, cfg) for lang, cfg in PLANTS.items()}
    out["gate_passed"] = all(out[l]["verifies"] for l in PLANTS)
    json.dump(out, open(R / "reports/section_coherence.json", "w"), indent=1); print("GATE", out["gate_passed"])
