"""Pre-registered (NOTES 2026-11-22): is the VMS an enciphered set of number tables? Synthetic medieval-style tables (mean motion, sine,
calendar), one table per page, one row per line, in four token formats; six word-identity statistics + type count. -> data/out_number_tables.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery
import key_invariant as KI, genre_wordorder as GW
def roman(n):
    if n == 0: return "n"                                   # medieval 'nulla'
    out = ""
    for v, s in ((1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= v: out += s; n -= v
    return out
def table(kind, rows, cols, rng):
    """rows of (deg, min) pairs or plain ints; returns list of rows, each a list of entries (int or (int, int))."""
    T = []
    if kind == "M":
        a = [rng.uniform(0.5, 40) for _ in range(cols)]; b = [rng.uniform(0, 360) for _ in range(cols)]; y0 = rng.randrange(1, 1400)
        for r in range(rows):
            row = [y0 + r if rng.random() < 0.5 else r + 1]
            for j in range(cols - 1):
                v = (a[j] * (r + 1) + b[j]) % 360; row.append((int(v), int(round((v % 1) * 60)) % 60))
            T.append(row)
    elif kind == "S":
        d0 = rng.randrange(0, 90 - rows) if rows < 90 else 0
        for r in range(rows):
            row = [d0 + r]
            for j in range(cols - 1):
                x = 60 * math.sin(math.radians(d0 + r + j * rng.choice((0, 0.5)))); row.append((int(x), int(round((x % 1) * 60)) % 60))
            T.append(row)
    else:
        dn = rng.randrange(1, 300); gn = rng.randrange(1, 20); ep = rng.randrange(0, 30)
        for r in range(rows):
            row = [dn + r, (dn + r) % 7 + 1, (gn + r) % 19 + 1, (ep + 11 * r) % 30]
            while len(row) < cols: row.append((dn * 3 + r * 5 + len(row)) % 60)
            T.append(row[:cols])
    return T
def fmt(e, F):
    if isinstance(e, tuple):
        d, m = e
        if F == "F1": return [str(d), str(m)]
        if F == "F2": return [roman(d), roman(m)]
        if F == "F3": return [f"{d}{m:02d}"]
        return [roman(d) + "." + roman(m)]
    return [str(e)] if F in ("F1", "F3") else [roman(e)]
def build(F, seed=0, target=35000):
    rng = random.Random(seed); pages, n, k = {}, 0, 0
    while n < target:
        rows = GW.PL[k % len(GW.PL)]; cols = rng.randint(4, 8); T = table(rng.choice("MSC"), rows, cols, rng)
        lines = [[t for e in row for t in fmt(e, F)] for row in T]; pages[f"p{k}"] = lines; n += sum(map(len, lines)); k += 1
    return pages
if __name__ == "__main__":
    REF, TOL = KI.REF, KI.TOL; res = {}
    print(f"{'format':28s} {'types':>6s} " + " ".join(f"{n.split('_')[0]:>7s}" for n in KI.INV) + "  in")
    print(f"{'VMS':28s} {7379:6d} " + " ".join(f"{REF[n]:7.3f}" for n in KI.INV))
    for F, desc in (("F1", "separate, Arabic"), ("F2", "separate, Roman"), ("F3", "deg+min fused, Arabic"), ("F4", "deg+min fused, Roman")):
        S = []; types = []
        for s in range(3):
            P = build(F, s); S.append(battery(P, seed=s)); types.append(len({w for v in P.values() for l in v for w in l}))
        st = {n: float(np.nanmean([x[n] for x in S])) for n in KI.INV}; ok = [n for n in KI.INV if abs(st[n] - REF[n]) <= TOL[n]]; nt = int(np.mean(types))
        res[F] = dict(desc=desc, stats=st, inside=ok, types=nt, positive=len(ok) >= 5 and abs(nt - 7379) <= 0.5 * 7379)
        print(f"{F + ' ' + desc:28s} {nt:6d} " + " ".join((f"{st[n]:7.3f}" + ('' if n in ok else '*'))[:8].rjust(8) for n in KI.INV) + f"  {len(ok)}/6{'  POSITIVE' if res[F]['positive'] else ''}")
    json.dump(res, open(D / "out_number_tables.json", "w"), indent=1)
