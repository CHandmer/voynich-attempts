"""POST-HOC G9 = G7 (slot x prev-glyph x page vocabulary, no redup) + paragraph-first-line tables + page vocabulary
that drifts down the page (multiplier interpolated between two Dirichlet draws by line index). alpha reused from v3.
Pre-stated reading: if D_A and D_C of G9 both fall within 2 sigma of VMS (0.238, 0.406), these two ingredients account for
the word-order information that G7 missed. -> data/out_g9.json"""
import sys, json, pathlib, random, math
from collections import Counter, defaultdict
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shootout as S, word_order_test as W
from minimal_model import slot
import shuffle_c_variants as SV   # pages with para flags, sp()
from vms.battery import battery, NAMES
TRP = {k: v for k, v in SV.pages.items() if SV.sp(k) == "train"}
C = defaultdict(Counter); CS = defaultdict(Counter); UNI = Counter()
for ls in TRP.values():
    for l, para in ls:
        for i, w in enumerate(l):
            sl = (para, slot(i, len(l))); CS[sl][w] += 1; UNI[w] += 1
            if i: C[(sl, l[i - 1][-1])][w] += 1
V = list(UNI); VI = {w: i for i, w in enumerate(V)}; P = np.array([UNI[w] for w in V], float); P /= P.sum()
arr = lambda c: (np.array([VI[w] for w in c]), np.array(list(c.values()), float))
CA = {k: arr(v) for k, v in C.items() if sum(v.values()) >= 20}; CSA = {k: arr(v) for k, v in CS.items()}
alpha = json.load(open(R / "data/out_minimal_model_v3.json"))["alpha"]
def gen(seed, drift=True, para=True):
    rng = random.Random(seed); nr = np.random.default_rng(seed); out = []
    for f, ls in SV.pages.items():
        m1 = nr.gamma(alpha * P) / (alpha * P); m2 = nr.gamma(alpha * P) / (alpha * P) if drift else m1
        nl = []
        for li, (l, ps) in enumerate(ls):
            t = li / max(1, len(ls) - 1); mult = (1 - t) * m1 + t * m2; n = len(l); line = []
            for i in range(n):
                sl = (ps and para, slot(i, n))
                if sl not in CSA: sl = (False, slot(i, n))
                a = CA.get((sl, line[-1][-1])) if i else None
                idx, w = a if a is not None else CSA[sl]
                w = w * mult[idx]; w = w / w.sum(); line.append(V[idx[int(np.searchsorted(np.cumsum(w), rng.random()))]])
            nl.append(line)
        out.append((SV.sp(f), nl))
    return out
if __name__ == "__main__":
    res = {}
    for name, kw in (("G9", {}), ("G9 - drift", dict(drift=False)), ("G9 - para tables", dict(para=False))):
        corp = gen(0, **kw); o = np.array([W.score(corp, s)["tf_bits_per_word"] for s in range(3)])
        r = {"orig": o.tolist()}
        for m, fn in (("A", lambda c, s: W.shuffle(c, "A", 100 + s)), ("C", lambda c, s: W.shuffle_slot(c, 200 + s))):
            sh = np.array([W.score(fn(corp, s), s)["tf_bits_per_word"] for s in range(3)])
            r["D" + m] = float(sh.mean() - o.mean()); r["sigma" + m] = float(math.sqrt(o.std(ddof=1) ** 2 + sh.std(ddof=1) ** 2))
        held = {f"p{i}": ls for i, (spl, ls) in enumerate(corp) if spl != "train"}
        r["battery_held"] = battery(held)
        res[name] = r; json.dump(res, open(R / "data/out_g9.json", "w"), indent=1)
        print(f"{name:18s} orig {o.mean():.3f} bits/word  D_A {r['DA']:+.3f}±{r['sigmaA']:.3f}  D_C {r['DC']:+.3f}±{r['sigmaC']:.3f}   (VMS 0.238 / 0.406; G7 0.164 / 0.139)", flush=True)
