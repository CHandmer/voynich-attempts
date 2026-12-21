"""Pre-registered (NOTES.md): spelling-route Rosetta. Stem profiles of affixes, identity rate within and across types, rewrite candidates validated
on held-out halves. -> data/out_rosetta_affix.json"""
import sys, json, pathlib, zlib
import numpy as np
from collections import Counter, defaultdict
from scipy.stats import binomtest
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import minimal_order_types as MT
OWN = MT.OWN
def words(keys): return Counter(w for k in keys for l in OWN[k] for w in l)
def affixes(c, kind, n, maxlen):
    a = Counter()
    for w, v in c.items():
        for L in range(1, min(maxlen, len(w) - 1) + 1): a[w[-L:] if kind == "suf" else w[:L]] += v
    return [x for x, _ in a.most_common(n)]
def profiles(c, aff, kind):
    P = {x: Counter() for x in aff}
    for w, v in c.items():
        for x in aff:
            if len(w) > len(x) and (w.endswith(x) if kind == "suf" else w.startswith(x)): P[x][w[:-len(x)] if kind == "suf" else w[len(x):]] += v
    return P
def M(c1, c2, aff, kind):
    p1, p2 = profiles(c1, aff, kind), profiles(c2, aff, kind); stems = sorted(set().union(*p1.values(), *p2.values())); si = {s: i for i, s in enumerate(stems)}
    def mat(p):
        X = np.zeros((len(aff), len(stems)))
        for i, x in enumerate(aff):
            for s, v in p[x].items(): X[i, si[s]] = np.sqrt(v)
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return mat(p1) @ mat(p2).T
def take(keys, target, rng):
    out, t = [], 0
    for k in rng.permutation(keys):
        if t >= target: break
        out.append(k); t += sum(len(l) for l in OWN[k])
    return out
def idrate(m): return float(np.mean(m.argmax(1) == np.arange(len(m))))
if __name__ == "__main__":
    T, _ = MT.page_types(OWN); h = lambda k: zlib.crc32(k.encode()); rng = np.random.default_rng(0)
    Ak = sorted([k for k in OWN if T[k] == 0], key=h); Bk = sorted([k for k in OWN if T[k] == 1], key=h)
    A1, A2, B1, B2 = Ak[0::2], Ak[1::2], Bk[0::2], Bk[1::2]; out = {}
    call = words(list(OWN))
    for kind, n, ml in (("suf", 25, 4), ("pre", 15, 3)):
        aff = affixes(call, kind, n, ml); r = {"affixes": aff}
        r["id_A1A2"] = idrate(M(words(A1), words(A2), aff, kind)); r["id_B1B2"] = idrate(M(words(B1), words(B2), aff, kind))
        nA = sum(words(Ak).values()); votes = defaultdict(Counter); ids = []
        for s in range(20):
            m = M(words(Ak), words(take(Bk, nA, rng)), aff, kind); ids.append(idrate(m))
            for i, x in enumerate(aff): votes[x][aff[m[i].argmax()]] += 1
        r["id_AB"] = float(np.mean(ids)); r["AB_best"] = {x: votes[x].most_common(1)[0] for x in aff}
        # validation: choose on A1 vs B1 (token-matched), test on A2 vs B2 (token-matched)
        m1 = M(words(A1), words(take(B1, sum(words(A1).values()), rng)), aff, kind); m2 = M(words(A2), words(take(B2, sum(words(A2).values()), rng)), aff, kind)
        cand = [(i, int(m1[i].argmax())) for i in range(len(aff)) if m1[i].argmax() != i]
        rep = [(aff[i], aff[j], bool(m2[i, j] > m2[i, i]), round(float(m1[i, j] - m1[i, i]), 3), round(float(m2[i, j] - m2[i, i]), 3)) for i, j in cand]
        base = float(np.mean([m2[i, j] > m2[i, i] for i in range(len(aff)) for j in range(len(aff)) if j != i]))
        k = sum(x[2] for x in rep); bt = binomtest(k, len(rep), base, alternative="greater").pvalue if rep else 1.0
        r.update(candidates=rep, n_rep=k, n_cand=len(rep), base_rate=base, binom_p=bt)
        out[kind] = r
        print(kind, "identity A1A2 %.2f B1B2 %.2f AB %.2f" % (r["id_A1A2"], r["id_B1B2"], r["id_AB"]), "| candidates", len(rep), "replicate", k, "base %.3f p %.2g" % (base, bt))
        print("  AB best (non-identity):", {x: v for x, v in r["AB_best"].items() if v[0] != x})
        print("  H1 candidates (X, Y, replicates, H1 margin, H2 margin):", rep)
    json.dump(out, open(D / "out_rosetta_affix.json", "w"), indent=1)
