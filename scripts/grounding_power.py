"""Registered 2026-12-04 (NOTES): image-to-text grounding step 0 = material gate. Power of the per-pair exact rare-type sharing statistic.
-> reports/grounding_power.json"""
import sys, json, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
from genre_wordorder import OWN
P = json.load(open(R / "site/data/pages.json")); herb = [p for p in P if p.get("section") == "herbal" and f"{p['i']:03d}" in OWN]
allc = Counter(w for v in OWN.values() for l in v for w in l)
RARE = lambda w: 2 <= allc[w] <= 10 and len(w) >= 4
pg = [dict(i=p["i"], lang=p["lang"], W=[w for l in OWN[f"{p['i']:03d}"] for w in l]) for p in herb]
pg = [p for p in pg if len(p["W"]) >= 50]; n = len(pg); print("herbal pages", n, flush=True)
def rset(W): return {w for w in W if RARE(w) or w.startswith("§")}
def ctrls(a, b, partner, rng, k=20):
    c = [j for j in range(n) if abs(pg[j]["i"] - pg[a]["i"]) >= 10 and abs(pg[j]["i"] - pg[b]["i"]) >= 10 and pg[j]["lang"] == pg[partner]["lang"]
         and 1 / 1.5 <= len(pg[j]["W"]) / len(pg[partner]["W"]) <= 1.5]
    return list(rng.choice(c, min(k, len(c)), replace=False)) if c else []
def T(pairs, sets, rng):
    num = 0.0
    for a, b in pairs:
        s = len(sets[a] & sets[b]); cs = [len(sets[a] & sets[c]) for c in ctrls(a, b, b, rng)] + [len(sets[b] & sets[c]) for c in ctrls(a, b, a, rng)]
        num += s - (np.mean(cs) if cs else 0)
    return num
def far_pair(rng):
    while True:
        a, b = rng.choice(n, 2, replace=False)
        if abs(pg[a]["i"] - pg[b]["i"]) >= 10 and pg[a]["lang"] == pg[b]["lang"]: return int(a), int(b)
base = [rset(p["W"]) for p in pg]
# null distribution of T for N random matched pairs (no plant), built once per N
out = dict(n_pages=n, grid={})
for N in (6, 9, 12, 16, 24):
    rng = np.random.default_rng(N); nul = np.array([T([far_pair(rng) for _ in range(N)], base, rng) for _ in range(2000)])
    crit = float(np.quantile(nul, 0.99)); out["grid"][N] = dict(null_mean=float(nul.mean()), null_sd=float(nul.std()), crit=crit)
    for f in (1.0, 0.5, 0.3):
        hits = 0
        for r in range(200):
            pairs = [far_pair(rng) for _ in range(N)]; sets = list(base); m = max(1, round(f * N)) if f < 1 else N
            for t, (a, b) in enumerate(pairs[:m]):
                nm = f"§name{N}_{r}_{t}"; sets[a] = sets[a] | {nm}; sets[b] = sets[b] | {nm}
            hits += T(pairs, sets, rng) > crit
        out["grid"][N][f"power_f{f}"] = hits / 200
    print(N, out["grid"][N], flush=True)
for f in (1.0, 0.5, 0.3):
    out[f"N80_f{f}"] = next((N for N in out["grid"] if out["grid"][N][f"power_f{f}"] >= 0.8), None)
print({k: v for k, v in out.items() if k.startswith("N80")})
json.dump(out, open(R / "reports/grounding_power.json", "w"), indent=1)
