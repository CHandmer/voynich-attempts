"""Word-order statistic for the solver v2 claim rule (advisor 2026-12-02): the character 5-gram objective scores words one by one,
so a word-shuffled real case scores like a solution. WO = mean over adjacent decoded word pairs of log P(w2|w1) - log P(w2) under
a word bigram model (absolute discounting, d=0.75) fitted on the cell's LM corpus, minus the mean of the same over 20 random
permutations of the decoded words. Real text > 0; word-shuffled text ~ 0. Reads data/decipher/s2cells.json (decodes), CPU only.
-> data/decipher/s2wordorder.json"""
import sys, json, math, random, pathlib, collections, runpy
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
sys.argv = ["x"]; C = runpy.run_path(str(R / "scripts/solver2_cells.py"), run_name="lib"); D = C["D"]
class WB:
    def __init__(self, words, d=0.75):
        self.u = collections.Counter(words); self.N = sum(self.u.values()); self.b = collections.defaultdict(collections.Counter)
        for a, c in zip(words, words[1:]): self.b[a][c] += 1
        self.d = d; self.V = len(self.u) + 1
    def pu(self, w): return (self.u.get(w, 0) + 0.5) / (self.N + 0.5 * self.V)
    def lr(self, a, c):
        bc = self.b.get(a); pu = self.pu(c)
        if not bc: return 0.0
        t = sum(bc.values()); p = (max(bc.get(c, 0) - self.d, 0) + self.d * len(bc) * pu) / t
        return math.log(p) - math.log(pu)
def wo(dec, m):
    ws = [w for w in dec if w]
    if len(ws) < 50: return None
    real = np.mean([m.lr(a, c) for a, c in zip(ws, ws[1:])]); rng = random.Random(0); perm = []
    for _ in range(200):   # 200 permutations (was 20; advisor 2026-12-02: too noisy for a z >= 4 rule)
        p = ws[:]; rng.shuffle(p); perm.append(np.mean([m.lr(a, c) for a, c in zip(p, p[1:])]))
    return float(real - np.mean(perm)), float(np.std(perm))
if __name__ == "__main__":
    cells = json.load(open(D.OUT / "s2cells.json")); models = {}; out = {}
    for name, r in cells.items():
        if "decodes" not in r: continue
        lang = r.get("lang", "lat"); uf = r.get("uf", False); key = (lang, uf)
        if key not in models: models[key] = WB(D.clean(C["LANG"][lang][1](), fold=not uf))
        g = wo(r["decodes"], models[key])
        if g is None: continue
        out[name] = dict(wo_gain=g[0], perm_sd=g[1], word_acc=r.get("word_acc"), obj_heldout=r.get("obj_heldout"), null=r.get("null"))
        print(f"{name:32s} WO {g[0]:+.3f} (perm sd {g[1]:.3f})  acc {r.get('word_acc')}  ho {r.get('obj_heldout'):+.2f}", flush=True)
    json.dump(out, open(D.OUT / "s2wordorder.json", "w"), indent=1)
