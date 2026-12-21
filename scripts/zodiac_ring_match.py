"""Pre-registered 2026-11-20 (NOTES): near-identical words shared by the two halves of a split zodiac sign. ZL ring text (labelled external).
-> data/out_zodiac_ring_match.json"""
import sys, json, re, random, itertools, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
from zodiac_variants import units
P = json.load(open(R / "site/data/pages.json"))
def ws(t):
    t = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", t); t = re.sub(r"[{}']", "", t); return [w for w in re.split(r"[.,\s]+", t) if w and "?" not in w]
ORDER = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
RINGS, OUTER = {}, {}
for p in P:
    if p.get("section") != "zodiac": continue
    for f, lines in p["zl"].items():
        cc = [ws(l[2]) for l in lines if l[1] == "Cc"]; RINGS[f] = [units(w) for r in cc for w in r]; OUTER[f] = [units(w) for w in cc[0]]
assert set(RINGS) == set(ORDER), set(RINGS) ^ set(ORDER)
def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1): cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]
rng = random.Random(0)
def nm_dir(A, B, k=60, draws=200):
    out = []
    for _ in range(draws):
        b = rng.sample(B, min(k, len(B))); out.append(np.mean([any(lev(a, x) <= 1 for x in b) for a in A]))
    return float(np.mean(out))
def NM(a, b): return (nm_dir(RINGS[a], RINGS[b]) + nm_dir(RINGS[b], RINGS[a])) / 2
def align(A, B, gap=0.6):
    n, m = len(A), len(B); Dm = np.zeros((n + 1, m + 1)); Dm[:, 0] = np.arange(n + 1) * gap; Dm[0, :] = np.arange(m + 1) * gap
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c = lev(A[i - 1], B[j - 1]) / max(len(A[i - 1]), len(B[j - 1]))
            Dm[i, j] = min(Dm[i - 1, j - 1] + c, Dm[i - 1, j] + gap, Dm[i, j - 1] + gap)
    return Dm[n, m]
if __name__ == "__main__":
    pairs = list(itertools.combinations(ORDER, 2)); nm = {f"{a}|{b}": NM(a, b) for a, b in pairs}
    SAME = ["f70v1|f71r", "f71v|f72r1"]; obs = np.mean([nm[k] for k in SAME])
    others = list(nm.values()); combos = [np.mean(c) for c in itertools.combinations(others, 2)]; p = float(np.mean([c >= obs - 1e-12 for c in combos]))
    adj = [f"{a}|{b}" for a, b in zip(ORDER, ORDER[1:]) if f"{a}|{b}" not in SAME]
    rank = sorted(nm, key=lambda k: -nm[k])
    print(f"same-sign mean NM {obs:.3f} (f70v1|f71r {nm[SAME[0]]:.3f}, f71v|f72r1 {nm[SAME[1]]:.3f}); all pairs mean {np.mean(others):.3f}; p = {p:.4f}")
    print("ranks of same-sign pairs:", [rank.index(k) + 1 for k in SAME], "of", len(rank))
    print("adjacent non-same-sign:", {k: round(nm[k], 3) for k in adj}, "mean", round(np.mean([nm[k] for k in adj]), 3))
    print("top 8 pairs:", [(k, round(nm[k], 3)) for k in rank[:8]])
    al = {}
    for k in SAME + adj:
        a, b = k.split("|"); A, B = OUTER[a], OUTER[b]; o = align(A, B); null = []
        for _ in range(1000): Bs = B[:]; rng.shuffle(Bs); null.append(align(A, Bs))
        z = (np.mean(null) - o) / np.std(null); al[k] = dict(score=o, null=float(np.mean(null)), z=float(z)); print(f"order alignment {k}: z = {z:.2f} (positive = more parallel than shuffled)")
    # descriptive: the near-matched word pairs between the abril rings
    A, B = RINGS["f70v1"], RINGS["f71r"]; near = sorted({("".join(a), "".join(b), lev(a, b)) for a in A for b in B if lev(a, b) <= 2}, key=lambda x: (x[2], x[0]))
    print("abril near pairs (<=2 edits):", near)
    json.dump(dict(nm=nm, same=SAME, obs=obs, p=p, adjacent={k: nm[k] for k in adj}, align=al, abril_near=near), open(D / "out_zodiac_ring_match.json", "w"), indent=1)
