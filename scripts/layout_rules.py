"""POST-HOC: do two hand rules close the KN4->transformer gap? (stream S, Currier A and B separately)
 R1 line-length hazard: P(newline) multiplied by h(L)/hbar, L = glyphs since line start (binned by 4, from train counts).
 R2 paragraph-first: a line whose predecessor was short (< f * median train line length) is 'para-first';
    P(p), P(f) multiplied by beta_para there and beta_other elsewhere (renormalise). f, betas, and a hazard
    exponent gamma are fitted on VAL; scored on TEST. -> data/out_layout_rules.json"""
import sys, json, pathlib, math, itertools
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.streams import vms
import longrange as LR
def kn_dists(kn, prefix, text, V):
    full = prefix + text; n = len(prefix); out = np.zeros((len(text), len(V)))
    for i in range(len(text)):
        ctx = full[n + i - 3:n + i]
        out[i] = [kn.prob(ctx, v) for v in V]
    return out / out.sum(1, keepdims=True)
def hazard(train):
    reach, end = Counter(), Counter()
    for line in train.split("\n")[:-1]:
        L = len(line)
        for l in range(L + 1): reach[l // 4] += 1
        end[L // 4] += 1
    return {b: (end[b] + 0.5) / (reach[b] + 1) for b in reach}
def score(D, text, V, H, med, gamma, f, bpara, bother, use1=True, use2=True):
    vi = {v: i for i, v in enumerate(V)}; nl, pi_, fi = vi["\n"], vi.get("p"), vi.get("f")
    hbar = np.mean(list(H.values())); L = 0; prevlen = 999; tot = 0.0
    for i, ch in enumerate(text):
        p = D[i].copy()
        if use1: p[nl] *= (H.get(L // 4, hbar) / hbar) ** gamma
        if use2:
            para = prevlen < f * med; b = bpara if para else bother
            for j in (pi_, fi):
                if j is not None: p[j] *= b
        p /= p.sum(); tot -= math.log2(p[vi[ch]])
        if ch == "\n": prevlen, L = L, 0
        else: L += 1
    return tot / len(text)
if __name__ == "__main__":
    res = {}; tfres = json.load(open(R / "data/out_compress_tf.json"))
    for lang in ("A", "B"):
        d = vms(lang); V = sorted(set("".join(d.values()))); kn = LR.KN(d["train"], 4)
        Dv = kn_dists(kn, d["train"][-3:], d["val"], V); Dt = kn_dists(kn, d["train"][-3:], d["test"], V)
        H = hazard(d["train"]); med = float(np.median([len(l) for l in d["train"].split("\n")[:-1]]))
        best = None
        for gamma, f, bp, bo in itertools.product((0.5, 1.0, 1.5), (0.5, 0.7, 0.85), (1, 2, 4, 8), (0.5, 0.75, 1.0)):
            v = score(Dv, d["val"], V, H, med, gamma, f, bp, bo)
            if best is None or v < best[0]: best = (v, gamma, f, bp, bo)
        _, gamma, f, bp, bo = best
        base = score(Dt, d["test"], V, H, med, gamma, f, bp, bo, False, False)
        r1 = score(Dt, d["test"], V, H, med, gamma, f, bp, bo, True, False)
        r2 = score(Dt, d["test"], V, H, med, gamma, f, bp, bo, False, True)
        both = score(Dt, d["test"], V, H, med, gamma, f, bp, bo)
        tf = float(np.mean(tfres[f"VMS {lang}"]["S"]["tf"]))
        res[lang] = dict(params=dict(gamma=gamma, f=f, beta_para=bp, beta_other=bo, hazard_bins=len(H)), kn4=base, r1=r1, r2=r2, both=both, tf=tf,
                         closed=(base - both) / (base - tf))
        print(f"Currier {lang}: KN4 {base:.4f}  +R1 {r1:.4f}  +R2 {r2:.4f}  +both {both:.4f}  TF {tf:.4f}  gap closed {res[lang]['closed']*100:.0f}%  params {res[lang]['params']}", flush=True)
    json.dump(res, open(R / "data/out_layout_rules.json", "w"), indent=1)
