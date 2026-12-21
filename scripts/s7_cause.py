"""Pre-registered (NOTES 2026-11-22): what makes the drift along the line (S7)? Running-key re-spelling (H-key) vs vocabulary shift
(H-vocab) vs fitting words to the remaining space (H-fit). Own OCR, interior words of lines with >= 7 words, T1 glyph units.
-> data/out_s7_cause.json"""
import sys, json, math, random, collections, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import glyph_inventory_entropy as GIE
from genre_wordorder import OWN
T1 = GIE.UNITS["T1"]
def jsd(P, Q):
    keys = set(P) | set(Q); sp, sq = sum(P.values()), sum(Q.values()); h = 0.0
    for k in keys:
        p, q = P.get(k, 0) / sp, Q.get(k, 0) / sq; m = (p + q) / 2
        if p: h += 0.5 * p * math.log2(p / m)
        if q: h += 0.5 * q * math.log2(q / m)
    return h
def quint(lines):
    q = [[], []]
    for l in lines:
        mid = l[1:-1]
        if len(mid) < 5: continue
        for i, w in enumerate(mid):
            k = int(5 * i / len(mid))
            if k == 0: q[0].append(w)
            elif k >= 4: q[1].append(w)
    return q
def split(w):
    t = GIE.tok(w, T1); return t[0], "".join(t[1:])
def stats(lines):
    q0, q4 = quint(lines); r = {}
    c0, c4 = collections.Counter(w[0] for w in q0), collections.Counter(w[0] for w in q4); r["S7"] = jsd(c0, c4)
    # (1) length-matched: weight q4 tokens by P0(len)/P4(len)
    L0, L4 = collections.Counter(map(len, q0)), collections.Counter(map(len, q4)); n0, n4 = len(q0), len(q4)
    cw = collections.Counter()
    for w in q4: cw[w[0]] += (L0[len(w)] / n0) / (L4[len(w)] / n4) if L0[len(w)] else 0
    r["S7_len_matched"] = jsd(c0, cw)
    # (2) decomposition of whole-word JSD: stem term + initial-given-stem term (exact, via the mixture's conditionals)
    J0, J4 = collections.Counter(map(split, q0)), collections.Counter(map(split, q4)); s0, s4 = sum(J0.values()), sum(J4.values())
    P = {k: v / s0 for k, v in J0.items()}; Q = {k: v / s4 for k, v in J4.items()}; keys = set(P) | set(Q)
    M = {k: (P.get(k, 0) + Q.get(k, 0)) / 2 for k in keys}
    def marg(D): o = collections.Counter(); [o.__setitem__(s, o[s] + v) for (i, s), v in D.items()]; return o
    Ps, Qs, Ms = marg(P), marg(Q), marg(M)
    kl = lambda A, B: sum(a * math.log2(a / B[k]) for k, a in A.items() if a)
    stem = 0.5 * kl(Ps, Ms) + 0.5 * kl(Qs, Ms)
    r["word_jsd"] = 0.5 * kl(P, M) + 0.5 * kl(Q, M); r["stem_term"] = stem; r["init_given_stem_term"] = r["word_jsd"] - stem
    # coherence of per-stem initial shifts among the 30 commonest stems seen >= 10 times in both
    st = [s for s, _ in (collections.Counter(s for _, s in J0.elements()) + collections.Counter(s for _, s in J4.elements())).most_common(200)
          if sum(v for (i, x), v in J0.items() if x == s) >= 10 and sum(v for (i, x), v in J4.items() if x == s) >= 10][:30]
    inits = sorted({i for i, _ in keys}); V = []
    for s in st:
        a = np.array([J0.get((i, s), 0) for i in inits], float); b = np.array([J4.get((i, s), 0) for i in inits], float)
        V.append(b / b.sum() - a / a.sum())
    if len(V) >= 3:
        V = np.array(V); nv = np.linalg.norm(V, axis=1); ok = nv > 0; V = V[ok] / nv[ok, None]; C = V @ V.T
        r["shift_coherence"] = float((C.sum() - len(V)) / (len(V) * (len(V) - 1))); r["n_stems"] = int(len(V))
    else: r["shift_coherence"] = float("nan"); r["n_stems"] = len(V)
    r["mean_len_q0"], r["mean_len_q4"] = float(np.mean(list(map(len, q0)))), float(np.mean(list(map(len, q4))))
    return r
def permuted(lines, rng):
    out = []
    for l in lines:
        mid = l[1:-1]; rng.shuffle(mid); out.append([l[0]] + mid + [l[-1]] if len(l) >= 2 else l)
    return out
def run(lines, name, nperm=200):
    obs = stats(lines); rng = random.Random(0); null = [stats(permuted([list(l) for l in lines], rng)) for _ in range(nperm)]
    res = {"observed": obs, "null95": {k: float(np.nanpercentile([n[k] for n in null], 95)) for k in obs}, "null_mean": {k: float(np.nanmean([n[k] for n in null])) for k in obs}}
    o, n9 = obs, res["null95"]
    print(f"{name}: S7 {o['S7']:.4f} (null95 {n9['S7']:.4f}) | length-matched {o['S7_len_matched']:.4f} | word JSD {o['word_jsd']:.4f} = stem {o['stem_term']:.4f} "
          f"(null95 {n9['stem_term']:.4f}) + initial|stem {o['init_given_stem_term']:.4f} (null95 {n9['init_given_stem_term']:.4f}) | shift coherence "
          f"{o['shift_coherence']:.3f} (null95 {n9['shift_coherence']:.3f}, {o['n_stems']} stems) | mean len q0 {o['mean_len_q0']:.2f} q4 {o['mean_len_q4']:.2f}", flush=True)
    return res
if __name__ == "__main__":
    vms = [l for v in OWN.values() for l in v]; out = {"VMS own OCR": run(vms, "VMS own OCR")}
    import ga_scheme as GS, multilang_stats as M   # natural texts wrapped at VMS line lengths (word counts drawn from the VMS lines)
    KEY = {"latin": "Medieval Latin (herbal / natural-history register) (lat_med_herbal)"}; C = M.corpora(10 ** 9)
    lens = [len(l) for l in vms if len(l) >= 1]; rng = random.Random(1)
    for k in ("latin", "Italian (Dante)", "English (KJV)"):
        w = GS.clean(C[KEY.get(k, k)])[:40000]; L, i = [], 0
        while i < len(w): n = rng.choice(lens); L.append(w[i:i + n]); i += n
        out[k] = run(L, k)
    json.dump(out, open(R / "data/out_s7_cause.json", "w"), indent=1)
