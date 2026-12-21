"""Statistics battery for the generator shootout (pre-registered in NOTES.md). Input: dict page -> list of lines,
each line a list of words (EVA strings). Every statistic is computed here so references and generators are treated
identically."""
import math, random
from collections import Counter
import numpy as np

NAMES = ["S1_h2", "S2_zipf", "S3_hapax", "S4_wlen", "S5_line_start", "S6_line_end", "S7_gradient",
         "S8_cross_space_mi", "S9_top50_mi", "S10_redup", "S11_local_repeat", "S12_sameline_ratio"]

def _jsd(a, b):
    na, nb = sum(a.values()), sum(b.values())
    if not na or not nb: return float("nan")
    out = 0.0
    for k in set(a) | set(b):
        p, q = a.get(k, 0) / na, b.get(k, 0) / nb; m = (p + q) / 2
        if p: out += 0.5 * p * math.log2(p / m)
        if q: out += 0.5 * q * math.log2(q / m)
    return out

def _mi(pairs):
    c = Counter(pairs); n = sum(c.values())
    if not n: return 0.0
    a, b = Counter(), Counter()
    for (x, y), v in c.items(): a[x] += v; b[y] += v
    return sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in c.items())

def _mi_excess(lines, f, rng, reps=5):
    real = _mi([(f(x, "L"), f(y, "R")) for l in lines for x, y in zip(l, l[1:])])
    toks = [w for l in lines for w in l]; sh = []
    for _ in range(reps):
        t = toks[:]; rng.shuffle(t); it = iter(t); sl = [[next(it) for _ in l] for l in lines]
        sh.append(_mi([(f(x, "L"), f(y, "R")) for l in sl for x, y in zip(l, l[1:])]))
    return real - float(np.mean(sh))

def battery(pages, seed=0):
    rng = random.Random(seed)
    lines = [l for ls in pages.values() for l in ls if l]
    toks = [w for l in lines for w in l]
    r = {}
    # S1 h2 on glyphs incl. word space and line break
    s = "\n".join(" ".join(l) for l in lines)
    c1 = Counter(s); n = len(s); h1 = -sum(v / n * math.log2(v / n) for v in c1.values())
    c2 = Counter(zip(s, s[1:])); n2 = n - 1; H2 = -sum(v / n2 * math.log2(v / n2) for v in c2.values())
    r["S1_h2"] = H2 - h1
    # S2 Zipf, S3 hapax, S4 mean length
    cnt = Counter(toks); f = np.array(sorted(cnt.values(), reverse=True), float); rk = np.arange(1, len(f) + 1)
    m = (rk >= 5) & (rk <= min(1000, len(f)))
    r["S2_zipf"] = float(np.polyfit(np.log(rk[m]), np.log(f[m]), 1)[0]) if m.sum() > 10 else float("nan")
    r["S3_hapax"] = sum(1 for v in cnt.values() if v == 1) / len(cnt)
    r["S4_wlen"] = float(np.mean([len(w) for w in toks]))
    # S5/S6 line edges (lines with >=3 words)
    S, M, E, Ml = Counter(), Counter(), Counter(), Counter()
    for l in lines:
        if len(l) < 3: continue
        S[l[0][0]] += 1; E[l[-1][-1]] += 1
        for w in l[1:-1]: M[w[0]] += 1; Ml[w[-1]] += 1
    r["S5_line_start"] = _jsd(S, M); r["S6_line_end"] = _jsd(E, Ml)
    # S7 interior gradient
    q0, q4 = Counter(), Counter()
    for l in lines:
        mid = l[1:-1]
        if len(mid) < 5: continue
        for i, w in enumerate(mid):
            k = int(5 * i / len(mid))
            if k == 0: q0[w[0]] += 1
            elif k >= 4: q4[w[0]] += 1
    r["S7_gradient"] = _jsd(q0, q4)
    # S8 cross-space glyph MI, S9 top-50 word MI
    r["S8_cross_space_mi"] = _mi_excess(lines, lambda w, side: w[-1] if side == "L" else w[0], rng)
    top = {w for w, _ in cnt.most_common(50)}
    r["S9_top50_mi"] = _mi_excess(lines, lambda w, side: w if w in top else "UNK", rng)
    # S10 reduplication
    pairs = [(a, b) for l in lines for a, b in zip(l, l[1:])]
    r["S10_redup"] = sum(a == b for a, b in pairs) / max(len(pairs), 1)
    # S11 exact repeat in previous 3 lines vs random other page (words len>=3)
    keys = [k for k, v in pages.items() if len(v) > 3]; near = far = tot = 0
    for k in keys:
        ls = pages[k]; others = [o for o in keys if o != k]
        if not others: continue
        for j in range(3, len(ls)):
            pn = set(w for l in ls[j - 3:j] for w in l)
            o = pages[rng.choice(others)]; st = rng.randrange(0, len(o) - 2); pf = set(w for l in o[st:st + 3] for w in l)
            for w in ls[j]:
                if len(w) < 3: continue
                tot += 1; near += w in pn; far += w in pf
    r["S11_local_repeat"] = (near / tot) / max(far / tot, 1e-9) if tot else float("nan")
    # S12 same-line vs adjacent-line exact-repeat ratio
    same = adj = ns = na = 0
    for ls in pages.values():
        for l, nx in zip(ls, ls[1:]):
            l3 = [w for w in l if len(w) >= 3]; n3 = [w for w in nx if len(w) >= 3]
            for i in range(len(l3)):
                for j in range(i + 1, len(l3)): ns += 1; same += l3[i] == l3[j]
            for x in l3:
                for y in n3: na += 1; adj += x == y
    r["S12_sameline_ratio"] = (same / ns) / max(adj / na, 1e-9) if ns and na else float("nan")
    return r
