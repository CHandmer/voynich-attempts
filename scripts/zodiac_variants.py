"""Zodiac control, variant spellings (pre-registration in NOTES, power first). Casey's objection to zodiac_names.py: an exact-repeat test
assumes a name is always spelled the same way. Here a name is a hidden centre x; every token within one glyph-unit edit (substitute, insert,
delete one EVA unit; ch/sh/cth... count as one unit) of x counts as a spelling of it.
Units: the 8 zodiac canvases (126-133) in 7 sign groups (127 Aries dark + 128 Aries light are one sign, so they do not count against each other).
Words: own-OCR fragments + rotated-text OCR, >= 4 glyphs, no '?', as in zodiac_names.py.
Statistic: for each group g, S_g = max over centres x of the number of tokens in g within distance 1 of x, among centres whose
neighbourhood has NO token in any other group. T = sum_g S_g (one candidate name per sign). Centres: every zodiac type and every one-edit
variant of one (a centre need not itself be written).
Null: token permutation across the 8 canvases (sizes kept), like-for-like with the post-hoc test of zodiac_names.py. alpha = 0.01.
Power: plant one name per canvas into token-shuffled zodiac canvases, k copies, each copy respelled by one random edit with probability v.
  --power : planted power;  --real : the real number (only after the NOTES registration).  -> data/out_zodiac_variants.json"""
import sys, json, random, pathlib, numpy as np
from collections import Counter
import scipy.sparse as sp
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import zodiac_names as ZN
UNITS = ["cth", "ckh", "cph", "cfh", "ch", "sh", "q", "o", "a", "i", "n", "r", "l", "s", "d", "y", "e", "k", "t", "p", "f", "m", "g", "x"]
def units(w):
    out, i = [], 0
    while i < len(w):
        for u in UNITS:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return tuple(out)
ALPH = [u for u in UNITS if u not in ("cfh", "cph", "g", "x")]   # common units only for edits
def edits(t):
    s = set()
    for j in range(len(t) + 1):
        for a in ALPH: s.add(t[:j] + (a,) + t[j:])
    for j in range(len(t)):
        s.add(t[:j] + t[j + 1:])
        for a in ALPH:
            if a != t[j]: s.add(t[:j] + (a,) + t[j + 1:])
    return s
def respell(t, rng):
    while True:
        r = rng.random(); j = rng.randrange(len(t))
        if r < 0.6: n = t[:j] + (rng.choice(ALPH),) + t[j + 1:]
        elif r < 0.8: n = t[:j] + (rng.choice(ALPH),) + t[j:]
        else: n = t[:j] + t[j + 1:]
        if n != t and len(n) >= 4: return n
Z = ZN.Z; assert Z == list(range(126, 134)), Z
GROUP = {126: 0, 127: 1, 128: 1, 129: 2, 130: 3, 131: 4, 132: 5, 133: 6}; NG = 7
WZ = {i: [units(w) for w in ZN.WZ[i]] for i in Z}
class Index:
    """centre -> types within distance 1, as a sparse matrix over a type vocabulary (built per page set; centres from that set)."""
    def __init__(self, pages):
        types = sorted({t for p in pages for t in p}); self.tid = {t: k for k, t in enumerate(types)}
        cen = {}
        for t in types:
            for c in edits(t) | {t}: cen.setdefault(c, []).append(self.tid[t])
        rows, cols = [], []
        for r, (c, ts) in enumerate(cen.items()): rows += [r] * len(ts); cols += ts
        self.A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(cen), len(types))); self.cen = list(cen)
    def T(self, pages, detail=False):
        C = np.zeros((len(self.tid), NG))
        for i, p in zip(Z, pages):
            for t in p: C[self.tid[t], GROUP[i]] += 1
        N = self.A @ C; conf = (N > 0).sum(1) == 1; S = np.where(conf[:, None], N, 0).max(0)
        if not detail: return float(S.sum())
        best = []
        for g in range(NG):
            r = int(np.argmax(np.where(conf, N[:, g], 0))); x = self.cen[r]
            best.append(dict(group=g, S=int(S[g]), centre="".join(x),
                             tokens=sorted({"".join(t) for i, p in zip(Z, pages) if GROUP[i] == g for t in p if t == x or t in edits(x)})))
        return float(S.sum()), best
def pval(pages, rng, nperm):
    ix = Index(pages); t = ix.T(pages); flat = [w for p in pages for w in p]; sizes = [len(p) for p in pages]; null = []
    for _ in range(nperm):
        rng.shuffle(flat); k = 0; q = []
        for s in sizes: q.append(flat[k:k + s]); k += s
        null.append(ix.T(q))
    return (1 + sum(x >= t for x in null)) / (nperm + 1), t, float(np.mean(null)), ix
if __name__ == "__main__":
    rng = random.Random(1); out = json.load(open(D / "out_zodiac_variants.json")) if (D / "out_zodiac_variants.json").exists() else {}
    out["tokens"] = {i: len(WZ[i]) for i in Z}
    pool = [units(w) for i in ZN.REF for w in ZN.WR[i] if len(units(w)) >= 5]
    if "--power" in sys.argv:
        res = {}
        for v in (0.0, 0.5, 1.0):
            for k in (0, 2, 3, 5):
                if k == 0 and v > 0: continue
                ps = []
                for rep in range(40):
                    flat = [w for i in Z for w in WZ[i]]; rng.shuffle(flat); pages = []; j = 0
                    for i in Z:
                        p_ = flat[j:j + len(WZ[i])]; j += len(WZ[i]); name = rng.choice(pool) + rng.choice([(), ("y",), ("d", "y")])
                        for _ in range(k): p_[rng.randrange(len(p_))] = respell(name, rng) if rng.random() < v else name
                        pages.append(p_)
                    ps.append(pval(pages, rng, 200)[0])
                res[f"v{v}_k{k}"] = float(np.mean(np.array(ps) < 0.01)); print(f"respell prob {v}, k={k}: power at 0.01 = {res[f'v{v}_k{k}']:.2f}", flush=True)
        out["power"] = res
    if "--real" in sys.argv:
        pages = [WZ[i] for i in Z]; p, t, m, ix = pval(pages, rng, 2000); _, best = ix.T(pages, detail=True)
        out["real"] = dict(p=p, T=t, null_mean=m, best=best); print("real: T", t, "null mean", round(m, 2), "p", round(p, 4))
        for b in best: print(b)
    json.dump(out, open(D / "out_zodiac_variants.json", "w"), indent=1)
