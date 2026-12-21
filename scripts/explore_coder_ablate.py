"""POST-HOC (labelled in NOTES, after advisor review): (a) ablations M_cache+page-variant only / +global-variant only;
(b) all corpora truncated to a common token count with page-bootstrap SE on dV; (c) VMS with whole lines permuted across pages.
-> data/out_coder_ablate.json"""
import sys, json, math, random, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import procedure_coder as PC, multilang_stats as M
from collections import defaultdict, Counter
MODELS = {"cache": PC.Coder.EXP[:4], "var": PC.Coder.EXP, "pv": PC.Coder.EXP[:4] + ["pvar"], "gv": PC.Coder.EXP[:4] + ["gvar"]}
class C2(PC.Coder):
    def __init__(self, a):
        super().__init__(a); self.ctxc = defaultdict(Counter); self.alpha = {m: {e: 1.0 for e in ex} for m, ex in MODELS.items()}
        self.bits = {m: [] for m in ["char"] + list(MODELS)}; self.pid = []; self.cur = -1
    def new_page(self): super().new_page(); self.cur += 1
    def observe(self, w, k, code=True):
        e = self.experts(w, k); self.bits["char"].append(-math.log2(e["char"]))
        for m in MODELS:
            P, pi = self.mix(m, e); self.bits[m].append(-math.log2(P))
            for x in pi: self.alpha[m][x] += pi[x] * e[x] / P
        self.chars.append(len(w) + 1); self.pid.append(self.cur)
        PC.Coder.observe(self, w, k, code=False)
def trunc(pages, N):
    out, n = [], 0
    for p in pages:
        q = []
        for l in p:
            if n >= N: break
            l = l[:N - n]; q.append(l); n += len(l)
        if q: out.append(q)
        if n >= N: break
    return out
def run(pages, name, rng):
    alph = {ch for p in pages for l in p for w in l for ch in w}; c = C2(alph)
    for p in pages:
        c.new_page()
        for li, l in enumerate(p):
            if li: c.new_line()
            for i, w in enumerate(l): c.observe(w, c.key(i, l[i - 1] if i else None))
    b = {m: np.array(v) for m, v in c.bits.items()}; pid = np.array(c.pid); nW = len(pid)
    o = {m: float(b[m].mean()) for m in b}  # bits per word
    o["dV"] = o["cache"] - o["var"]; o["dPV"] = o["cache"] - o["pv"]; o["dGV"] = o["cache"] - o["gv"]; o["dC"] = o["char"] - o["cache"]
    d = b["cache"] - b["var"]; byp = defaultdict(list)
    for i, p in enumerate(pid): byp[p].append(d[i])
    P = list(byp); bs = []
    for _ in range(200):
        s = [rng.choice(P) for _ in P]; x = np.concatenate([byp[q] for q in s]); bs.append(x.mean())
    o["dV_se"] = float(np.std(bs)); o["tokens"] = nW
    print(f"{name:34s} tok {nW:6d} | bits/word char {o['char']:.2f} cache {o['cache']:.2f} var {o['var']:.2f} | dC {o['dC']:.3f} dV {o['dV']:.3f} ± {o['dV_se']:.3f} | +page-var only {o['dPV']:.3f} | +global-var only {o['dGV']:.3f}", flush=True)
    return o
if __name__ == "__main__":
    rng = random.Random(0); OUT = {}
    own = json.load(open(R / "data/ocr/own_transcription.json"))
    OWN = [p for p in ([[w for w in t.split() if "?" not in w] for _, t in own[sc] if [w for w in t.split() if "?" not in w]] for sc in sorted(own)) if p]
    C = M.corpora(10 ** 9)
    LK = ["Latin (Descartes+Pliny)", "Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Italian (Dante)", "German (Faust)", "Old Czech (ces_old)"]
    langs = {k: PC.layout_pages([x for x in C[k] if x][:35000], OWN) for k in LK}
    import shootout as SH, gen_crosspage as GX
    ctrl = {"G2": [v for s in range(3) for v in SH.GENS["G2 self-citation"](s).values()], "G2x": GX.G2x(0)}
    lines = [l for p in OWN for l in p]; r2 = random.Random(1); r2.shuffle(lines); it = iter(lines)
    perm = [[next(it) for _ in p] for p in OWN]
    N = min(sum(len(l) for p in x for l in p) for x in list(langs.values()) + list(ctrl.values()))
    print("common token count", N, flush=True); OUT["N"] = N
    OUT["VMS own"] = run(trunc(OWN, N), "VMS own OCR", rng)
    OUT["VMS own, lines permuted across pages"] = run(trunc(perm, N), "VMS own, lines permuted", rng)
    for k, v in langs.items(): OUT[k] = run(trunc(v, N), k[:34], rng)
    for k, v in ctrl.items(): OUT[k] = run(trunc(v, N), k, rng)
    json.dump(OUT, open(R / "data/out_coder_ablate.json", "w"), indent=1)
