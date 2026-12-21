"""Key-invariant battery: S2, S3, S9, S10 as in vms/battery.py; S11u/S12u = S11/S12 over ALL words (no length filter), so a word-level key
leaves them unchanged. (Correction 2026-11-22.)"""
import random
from vms.battery import battery
INVU = ["S2_zipf", "S3_hapax", "S9_top50_mi", "S10_redup", "S11u", "S12u"]
def s11_s12(pages, seed=0):
    rng = random.Random(seed); keys = [k for k, v in pages.items() if len(v) > 3]; near = far = tot = 0
    for k in keys:
        ls = pages[k]; others = [o for o in keys if o != k]
        if not others: continue
        for j in range(3, len(ls)):
            pn = set(w for l in ls[j - 3:j] for w in l); o = pages[rng.choice(others)]; st = rng.randrange(0, len(o) - 2); pf = set(w for l in o[st:st + 3] for w in l)
            for w in ls[j]: tot += 1; near += w in pn; far += w in pf
    s11 = (near / tot) / max(far / tot, 1e-9) if tot else float("nan")
    same = adj = ns = na = 0
    for ls in pages.values():
        for l, nx in zip(ls, ls[1:]):
            for i in range(len(l)):
                for j in range(i + 1, len(l)): ns += 1; same += l[i] == l[j]
            for x in l:
                for y in nx: na += 1; adj += x == y
    s12 = (same / ns) / max(adj / na, 1e-9) if ns and na else float("nan")
    return s11, s12
def battery_inv(pages, seed=0):
    r = battery(pages, seed=seed); r["S11u"], r["S12u"] = s11_s12(pages, seed); return {k: r[k] for k in INVU}
