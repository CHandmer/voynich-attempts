"""Amendment v2 (NOTES 2026-11-22, post-hoc): nearest-centroid classification of choice dynamics; interpolated bits estimate."""
import sys, json, random, pathlib, collections, math
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import core_syllable as CS, human_random as HR
from genre_wordorder import OWN
def vec(lines):
    F = [[HR.feats(w) for w in l] for l in lines]; real = HR.stats(F); rng = random.Random(0); N = [HR.stats([rng.sample(l, len(l)) for l in F]) for _ in range(30)]
    return [real[v][j] / np.mean([n[v][j] for n in N]) for v in ("prefix", "suffix") for j in (0, 1)]
def synth(kind, seed, n=34985):
    rng = random.Random(seed); toks = [w for v in OWN.values() for l in v for w in l]; d = [CS.dec(w) for w in toks]
    P = collections.Counter(p for p, c, s in d); S = collections.Counter(s for p, c, s in d); cores = [c for p, c, s in d]
    def wt(k, prev, prev2):
        if kind == "avoid": return (0.8 if k == prev else 1) * (1.1 if (k == prev2 and k != prev) else 1)
        if kind == "perseverate": return 1.25 if k == prev else 1
        return 1
    def draw(cnt, prev, prev2): ks = list(cnt); return rng.choices(ks, [cnt[k] * wt(k, prev, prev2) for k in ks])[0]
    out = []
    for l in [l for v in CS.lay(list(range(n)), n).values() for l in v]:
        pp = [None, None]; ss = [None, None]; row = []
        for _ in l: p = draw(P, pp[-1], pp[-2]); s = draw(S, ss[-1], ss[-2]); pp.append(p); ss.append(s); row.append(p + rng.choice(cores) + s)
        out.append(row)
    return out
def job(a):
    cls, name, lines = a; return cls, name, vec(lines)
def bits(pages):
    keys = sorted(pages); test = set(keys[::5]); trk = [k for k in keys if k not in test]; val = set(trk[::4])
    def seq(k): return [[(f["prefix"], f["suffix"]) for f in (HR.feats(w) for w in l)] for l in pages[k]]
    def fit(ks):
        u = collections.Counter(); b = collections.defaultdict(collections.Counter)
        for k in ks:
            for l in seq(k):
                for i, s in enumerate(l): u[s] += 1; b[l[i - 1] if i else "<s>"][s] += 1
        return u, b
    def H(ks, u, b, lam):
        V = len(u) + 1; tot = sum(u.values()); h = n = 0
        for k in ks:
            for l in seq(k):
                for i, s in enumerate(l):
                    pu = (u[s] + .5) / (tot + .5 * V); c = b.get(l[i - 1] if i else "<s>"); pb = c[s] / sum(c.values()) if c else 0
                    h -= math.log2(lam * pb + (1 - lam) * pu); n += 1
        return h / n
    u, b = fit([k for k in trk if k not in val]); lam = min((x / 10 for x in range(10)), key=lambda l: H(val, u, b, l)); u, b = fit(trk)
    h0, h1 = H(test, u, b, 0), H(test, u, b, lam); wpp = np.mean([sum(map(len, pages[k])) for k in test])
    return dict(lam=lam, h_unigram=h0, h_prev=h1, saved_per_word=h0 - h1, saved_per_page=(h0 - h1) * wpp)
if __name__ == "__main__":
    TX = CS.texts(); jobs = []
    for k in ("dice", "avoid", "perseverate"): jobs += [(k, f"{k} s{s}", synth(k, 200 + s + 31 * len(k))) for s in range(8)]
    for t in ("Latin herbal", "Dante (it)"):
        W = TX[t]
        for s in range(4): st = random.Random(s).randrange(0, max(1, len(W) - 34985)); jobs.append(("language", f"{t} seg{s}", HR.ranksub(W[st:st + 34985])))
    RC = json.load(open(D / "out_robust_checks.json")); DL = {"VMS pooled": OWN, "VMS A": {k: OWN[k] for k in RC["dialect_A"]["pages"]}, "VMS B": {k: OWN[k] for k in RC["dialect_B"]["pages"]}}
    jobs += [("vms", k, [l for v in p.values() for l in v]) for k, p in DL.items()]
    with ProcessPoolExecutor(8) as ex: res = list(ex.map(job, jobs))
    C = [(c, n, np.array(v)) for c, n, v in res if c != "vms"]; X = np.array([v for _, _, v in C]); sd = X.std(0)
    def classify(v, excl=None):
        cent = {c: np.mean([x for cc, n, x in C if cc == c and n != excl], 0) for c in ("dice", "avoid", "perseverate", "language")}
        return min(cent, key=lambda c: np.linalg.norm((v - cent[c]) / sd)), {c: float(np.linalg.norm((v - cent[c]) / sd)) for c in cent}
    acc = np.mean([classify(v, n)[0] == c for c, n, v in C]); valid = acc >= 0.9
    print(f"{'':28s} prefR1  prefR2  sufR1  sufR2   class (distances)")
    for c, n, v in res:
        lab, dist = classify(np.array(v), n if c != "vms" else None); print(f"{n:28s} " + " ".join(f"{x:6.3f}" for x in v) + f"   {lab:12s} " + " ".join(f"{k[:5]} {d:.1f}" for k, d in dist.items()))
    print(f"\ncontrol leave-one-out accuracy {acc:.2f} -> {'VALID' if valid else 'FAILED'}")
    OUT = dict(valid=bool(valid), acc=float(acc), runs={n: dict(cls=c, vec=list(map(float, v)), label=classify(np.array(v), n if c != "vms" else None)[0]) for c, n, v in res})
    for k, p in DL.items(): b = bits(p); OUT[k + " bits"] = b; print(f"{k}: (prefix,suffix) {b['h_unigram']:.2f} bits/word unigram, {b['h_prev']:.2f} given previous pair (lam {b['lam']}); saved {b['saved_per_word']:.2f} bits/word = {b['saved_per_page']:.0f} bits/page")
    json.dump(OUT, open(D / "out_human_random_v2.json", "w"), indent=1, default=float)
