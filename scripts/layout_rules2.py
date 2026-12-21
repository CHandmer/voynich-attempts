"""POST-HOC: R3 (p/f boosted once a p/f has occurred in the current line) and R1' (newline hazard from |L - previous
line length|). Parameters fitted on VAL, scored on TEST. -> data/out_layout_rules2.json"""
import sys, json, pathlib, math, itertools
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.streams import vms
import longrange as LR
from layout_rules import kn_dists
def score(D, text, V, b3, s1, use3=True, use1=True):
    vi = {v: i for i, v in enumerate(V)}; nl = vi["\n"]; pf = [vi[c] for c in "pf" if c in vi]
    L = 0; prevlen = None; seen = False; tot = 0.0
    for i, ch in enumerate(text):
        p = D[i].copy()
        if use3 and seen:
            for j in pf: p[j] *= b3
        if use1 and prevlen is not None:
            p[nl] *= math.exp(-abs(L - prevlen) / s1) * 3   # peaked at previous line's length
        p /= p.sum(); tot -= math.log2(p[vi[ch]])
        if ch == "\n": prevlen, L, seen = L, 0, False
        else:
            L += 1; seen = seen or ch in "pf"
    return tot / len(text)
if __name__ == "__main__":
    res = {}; tfres = json.load(open(R / "data/out_compress_tf.json"))
    for lang in ("A", "B"):
        d = vms(lang); V = sorted(set("".join(d.values()))); kn = LR.KN(d["train"], 4)
        Dv = kn_dists(kn, d["train"][-3:], d["val"], V); Dt = kn_dists(kn, d["train"][-3:], d["test"], V)
        b3 = min((1, 1.5, 2, 3, 5, 8), key=lambda b: score(Dv, d["val"], V, b, 5, True, False))
        s1 = min((2, 4, 8, 16, 32), key=lambda s: score(Dv, d["val"], V, 1, s, False, True))
        base = score(Dt, d["test"], V, 1, 1, False, False); r3 = score(Dt, d["test"], V, b3, s1, True, False)
        r1 = score(Dt, d["test"], V, b3, s1, False, True); both = score(Dt, d["test"], V, b3, s1)
        tf = float(np.mean(tfres[f"VMS {lang}"]["S"]["tf"]))
        res[lang] = dict(b3=b3, s1=s1, kn4=base, r3=r3, r1p=r1, both=both, tf=tf, closed=(base - both) / (base - tf))
        print(f"Currier {lang}: KN4 {base:.4f} +R3(b={b3}) {r3:.4f} +R1'(s={s1}) {r1:.4f} both {both:.4f} TF {tf:.4f} closed {res[lang]['closed']*100:.0f}%", flush=True)
    json.dump(res, open(R / "data/out_layout_rules2.json", "w"), indent=1)
