"""Pre-registered (NOTES 2026-11-24): class-smoothed KN spelling mixed per character with KN-4. -> data/out_spell_class.json"""
import sys, json, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import info_ledger as IL, spell_tags as ST, spell_kn as SK
from info_ledger import LOG2
def classes(words, k, seed=0):
    """k-means over [left-neighbour dist, right-neighbour dist] of each character ('^' start, '$' end), 10 restarts."""
    L = collections.defaultdict(collections.Counter); Rr = collections.defaultdict(collections.Counter)
    for w in words:
        s = "^" + w + "$"
        for i in range(1, len(s) - 1): L[s[i]][s[i - 1]] += 1; Rr[s[i]][s[i + 1]] += 1
    ch = sorted(L); al = sorted(set(ch) | {"^", "$"})
    X = np.array([[L[c][a] / sum(L[c].values()) for a in al] + [Rr[c][a] / sum(Rr[c].values()) for a in al] for c in ch])
    best, lab = 9e9, None
    for r in range(10):
        g = np.random.default_rng(seed + r); C = X[g.choice(len(X), k, replace=False)]
        for _ in range(100):
            a = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
            C2 = np.array([X[a == j].mean(0) if (a == j).any() else C[j] for j in range(k)])
            if np.allclose(C2, C): break
            C = C2
        e = ((X - C[a]) ** 2).sum()
        if e < best: best, lab = e, a
    m = {c: str(int(l)) for c, l in zip(ch, lab)}; m["^"] = "S"; m["$"] = "E"; return m
class Mix:
    def __init__(self, cls, n=6, d=0.75):
        self.cls = cls; self.n = n; self.d = d; self.base = SK.KN(4); self.C = [collections.defaultdict(collections.Counter) for _ in range(n)]
        self.tot = [collections.Counter() for _ in range(n)]; self.W = collections.defaultdict(lambda: np.array([0.5, 0.5])); self.A = set(["$"])
    def _key(self, s, i, j):
        if j == 0: return ()
        return (s[i - 1],) + tuple(self.cls.get(c, "?") for c in s[max(0, i - j):i - 1][::-1])
    def pcl(self, s, i):
        pr = 1.0 / (len(self.A) + 50); x = s[i]
        for j in range(self.n):
            h = self._key(s, i, j); t = self.C[j].get(h)
            if not t: break
            pr = (max(t[x] - self.d, 0) + self.d * len(t) * pr) / self.tot[j][h]
        return pr
    def _b(self, i, s): return "end" if i == len(s) - 1 else min(i - 3, 3)     # s is padded with 3 '^' for KN-4
    def p(self, w):
        s = self.base._s(w); lp = 0.0
        for i in range(3, len(s)):
            pv = np.array([self.base.pc(s, i), self.pcl(s, i)]); lp += LOG2(float(self.W[self._b(i, s)] @ pv))
        return 2.0 ** lp
    def first(self, f):
        """exact probability that a word starts with character f (first step of p)."""
        s = self.base._s(f + "x")[:4] + "$"; pv = np.array([self.base.pc(s, 3), self.pcl(s, 3)]); return float(self.W[0] @ pv)
    def update(self, w):
        s = self.base._s(w)
        for i in range(3, len(s)):
            b = self._b(i, s); pv = np.array([self.base.pc(s, i), self.pcl(s, i)]); post = self.W[b] * pv; post /= post.sum()
            self.W[b] = 0.99 * post + 0.005
            x = s[i]; self.A.add(x)
            for j in range(self.n - 1, -1, -1):
                h = self._key(s, i, j); first = self.C[j][h][x] == 0; self.C[j][h][x] += 1; self.tot[j][h] += 1
                if not first: break
        self.base.update(w)
KS = [4, 6, 8]
def vms_train_words():
    from vms.streams import _sp
    split0 = json.load(open(D / "ocr/split/folio_split.json"))
    return [w for p, s, ls in IL.vms_pages() if _sp(p, split0) != "test" for ws, ps, _ in ls for w in ws]
def heldout(a):
    k, cfg = a; cl = classes(vms_train_words(), k); ST.SpellT = lambda tag: Mix(cl)
    r = ST.heldout((None, cfg)); r["k"] = k; r["classes"] = cl; return r
def whole(a):
    k, name = a; cl = classes([w for p, s, ls in IL.get(name) for ws, ps, _ in ls for w in ws], k); ST.SpellT = lambda tag: Mix(cl)
    r = ST.whole((None, name)); r["k"] = k; return r
if __name__ == "__main__":
    with ProcessPoolExecutor(10) as ex:
        H = list(ex.map(heldout, [(k, c) for k in KS for c in ("M1", "M4")])); W = list(ex.map(whole, [(k, t) for k in KS for t in ("VMS", "wrap:bible:Latin", "verse:Maerlant")]))
    kn = json.load(open(D / "out_spell_kn.json")); kh = {r["cfg"]: r["mid"] for r in kn["heldout"] if r["order"] == 4}
    kw = {r["text"]: r["bpw"] for r in kn["whole"] if r["order"] == 4}; summ = {}
    for k in KS:
        h = {r["cfg"]: r["mid"] for r in H if r["k"] == k}; g = {r["text"]: kw[r["text"]] - r["bpw"] for r in W if r["k"] == k}
        summ[k] = dict(M1_mid=h["M1"], M4_mid=h["M4"], M1_gain_over_KN4=kh["M1"] - h["M1"], M4_gain_over_KN4=kh["M4"] - h["M4"], whole_gain_over_KN4=g,
                       carries=bool(kh["M1"] - h["M1"] >= 0.06), vms_specific=bool(g["VMS"] >= 2 * max(g["wrap:bible:Latin"], g["verse:Maerlant"], 1e-9)),
                       classes=next(r["classes"] for r in H if r["k"] == k))
    print(json.dumps(summ, indent=1)); json.dump(dict(summary=summ, heldout=H, whole=W), open(D / "out_spell_class.json", "w"), indent=1)
