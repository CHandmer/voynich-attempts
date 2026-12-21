"""POST-HOC (labelled in NOTES): warm-start regeneration. Code the first half of the own-OCR pages with M_var, then SAMPLE the
second half's layout from the coder (updating on its own samples). Battery of sampled 2nd half vs real 2nd half. -> data/out_coder_warm.json"""
import sys, json, math, random, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import procedure_coder as PC
from vms.battery import battery, NAMES
own = json.load(open(R / "data/ocr/own_transcription.json"))
OWN = [p for p in ([[w for w in t.split() if "?" not in w] for _, t in own[sc] if [w for w in t.split() if "?" not in w]] for sc in sorted(own)) if p]
h = len(OWN) // 2; alph = {c for p in OWN for l in p for w in l for c in w}
real2 = {i: p for i, p in enumerate(OWN[h:])}; ref = battery(real2)
rng0 = random.Random(0); boots = []
for _ in range(100):
    ks = [rng0.randrange(len(real2)) for _ in real2]; boots.append(battery({j: real2[k] for j, k in enumerate(ks)}))
bsd = {n: float(np.nanstd([b[n] for b in boots])) for n in NAMES}; runs = []
for s in range(5):
    rng = random.Random(s); c = PC.make(alph)
    for p in OWN[:h]:
        c.new_page()
        for li, l in enumerate(p):
            if li: c.new_line()
            for i, w in enumerate(l): c.observe(w, c.key(i, l[i - 1] if i else None))  # fixed: every seed learns the weights (advisor review)
    W = {k: round(v / sum(c.alpha['var'].values()), 3) for k, v in c.alpha['var'].items()}; print('weights at hand-over', W, flush=True)
    gen = {}
    for pi, p in enumerate(OWN[h:]):
        c.new_page(); np_ = []
        for li, l in enumerate(p):
            if li: c.new_line()
            line = []
            for i in range(len(l)):
                k = c.key(i, line[-1] if i else None); w = c.sample(k, rng); c.observe(w, k); line.append(w)
            np_.append(line)
        gen[pi] = np_
    runs.append(battery(gen, seed=s)); print("seed", s, {n: round(runs[-1][n], 3) for n in NAMES}, flush=True)
mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
tol = {n: 2 * math.sqrt(bsd[n] ** 2 + sd[n] ** 2) for n in NAMES}; ok = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
print(f"warm-start sampled 2nd half: {sum(ok.values())}/12")
for n in NAMES: print(f"  {n:20s} sample {mean[n]:8.3f}  real 2nd half {ref[n]:8.3f}  tol {tol[n]:.3f} {'' if ok[n] else 'FAIL'}")
json.dump(dict(ref=ref, mean=mean, sd=sd, tol=tol, passed=ok, score=sum(ok.values())), open(R / "data/out_coder_warm.json", "w"), indent=1)
