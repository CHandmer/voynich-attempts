"""Pre-registered (NOTES 2026-11-24): interpolated Kneser-Ney character spelling base, orders 4-6, D = 0.75 fixed. -> data/out_spell_kn.json"""
import sys, json, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
import info_ledger as IL, spell_tags as ST
from info_ledger import LOG2
class KN:
    def __init__(self, n, d=0.75):
        self.n, self.d = n, d; self.C = [collections.defaultdict(collections.Counter) for _ in range(n)]   # C[k][ctx of len k][char]
        self.tot = [collections.Counter() for _ in range(n)]; self.A = set(["$"])
    def _s(self, w): return "^" * (self.n - 1) + w + "$"
    def pc(self, s, i):
        pr = 1.0 / (len(self.A) + 50); x = s[i]
        for k in range(self.n):                           # k = context length, low to high
            h = s[i - k:i]; t = self.C[k].get(h)
            if not t: break
            T = self.tot[k][h]; pr = (max(t[x] - self.d, 0) + self.d * len(t) * pr) / T
        return pr
    def p(self, w):
        s = self._s(w); lp = 0.0
        for i in range(self.n - 1, len(s)): lp += LOG2(self.pc(s, i))
        return 2.0 ** lp
    def update(self, w):
        s = self._s(w)
        for i in range(self.n - 1, len(s)):
            x = s[i]; self.A.add(x)
            for k in range(self.n - 1, -1, -1):           # top: raw count; cascade continuation count on first occurrence
                h = s[i - k:i]; first = self.C[k][h][x] == 0; self.C[k][h][x] += 1; self.tot[k][h] += 1
                if not first: break
ORD = [4, 5, 6]
def heldout(a):
    n, cfg = a; ST.SpellT = lambda tag, n=n: KN(n)      # reuse spell_tags harness, swapping the spelling class
    r = ST.heldout((None, cfg)); r["order"] = n; return r
def whole(a):
    n, name = a; ST.SpellT = lambda tag, n=n: KN(n); r = ST.whole((None, name)); r["order"] = n; return r
if __name__ == "__main__":
    with ProcessPoolExecutor(9) as ex:
        H = list(ex.map(heldout, [(n, c) for n in ORD for c in ("M1", "M4")])); W = list(ex.map(whole, [(n, t) for n in ORD for t in ("VMS", "wrap:bible:Latin", "verse:Maerlant")]))
    base = {("M1"): 11.265, ("M4"): 10.918}; wb = {"VMS": 11.389, "wrap:bible:Latin": 13.145, "verse:Maerlant": 11.852}   # untagged WB rows of out_spell_tags.json, same harness
    summ = {}
    for n in ORD:
        h = {r["cfg"]: r["mid"] for r in H if r["order"] == n}; g = {r["text"]: wb[r["text"]] - r["bpw"] for r in W if r["order"] == n}
        summ[n] = dict(M1_mid=h["M1"], M4_mid=h["M4"], M1_gain=base["M1"] - h["M1"], share_of_0p217=(base["M1"] - h["M1"]) / 0.217, M4_gain=base["M4"] - h["M4"],
                       M4_vs_tf_word2_gap=h["M4"] - 10.655, whole_gain=g, closes=bool(h["M1"] <= 11.15),
                       vms_specific=bool(g["VMS"] >= 2 * max(g["wrap:bible:Latin"], g["verse:Maerlant"], 1e-9)))
    print(json.dumps(summ, indent=1)); json.dump(dict(summary=summ, heldout=H, whole=W), open(D / "out_spell_kn.json", "w"), indent=1)
