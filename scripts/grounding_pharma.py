"""Registered 2026-12-04 (NOTES): grounding pharma half, page-level exact rare-type sharing on the Petersen pairs. Power gate first.
-> reports/grounding_pharma.json"""
import sys, json, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
from genre_wordorder import OWN
P = json.load(open(R / "site/data/pages.json")); byi = {p["i"]: p for p in P}
allc = Counter(w for v in OWN.values() for l in v for w in l)
RARE = lambda w: 2 <= allc[w] <= 10 and len(w) >= 4
txt = {i: [w for l in OWN[f"{i:03d}"] for w in l] for i in byi if f"{i:03d}" in OWN}
herb = [i for i in txt if byi[i].get("section") == "herbal" and len(txt[i]) >= 20]
def pcanvas(f): return next(p["i"] for p in P if p.get("section") == "pharmaceutical" and f in p["folios"])
PP = json.load(open(R / "data/pharma/petersen_pairs.json"))["pairs"]
pairs = sorted({(pcanvas(p["pharma_page"]), p["herbal_canvas"]) for p in PP if p["use"]})
pairs = [(a, b) for a, b in pairs if b in herb]
seen = Counter(w for r in json.load(open(R / "data/out_pharma_petersen.json"))["rows"] for w in r["words"])
print("pairs", len(pairs), "pharma pages", len({a for a, _ in pairs}), "seen label words", dict(seen), flush=True)
def sets(drop_seen):
    S = {}
    for i, W in txt.items():
        W2 = list(W)
        if drop_seen and byi[i].get("section") == "pharmaceutical":
            for w, c in seen.items():
                for _ in range(c):
                    if w in W2: W2.remove(w)
        S[i] = {w for w in W2 if RARE(w)}
    return S
paired = {a: {b for x, b in pairs if x == a} for a, _ in pairs}
def ctrl(a, b):
    return [h for h in herb if h not in paired[a] and byi[h]["lang"] == byi[b]["lang"] and 1 / 1.5 <= len(txt[h]) / len(txt[b]) <= 1.5]
C = {(a, b): ctrl(a, b) for a, b in pairs}
def T(S, prs):
    return sum(len(S[a] & S[b]) - np.mean([len(S[a] & S[c]) for c in C[(a, b0)]]) for (a, b), b0 in zip(prs, [b for _, b in pairs]))
def null(S, rng, k=2000):
    return np.array([T(S, [(a, rng.choice(C[(a, b)])) for a, b in pairs]) for _ in range(k)])
out = dict(n_pairs=len(pairs), pairs=pairs)
rng = np.random.default_rng(7); S0 = sets(True); nul = null(S0, rng); crit = float(np.quantile(nul, 0.99))
out["null"] = dict(mean=float(nul.mean()), sd=float(nul.std()), crit=crit); pw = {}
for f in (1.0, 0.5, 0.3):
    hits = 0
    for r in range(200):
        S = {k: set(v) for k, v in S0.items()}; m = len(pairs) if f == 1 else max(1, round(f * len(pairs)))
        for t, k in enumerate(rng.choice(len(pairs), m, replace=False)):
            a, b = pairs[k]; nm = f"§n{r}_{t}"; S[a].add(nm); S[b].add(nm)
        hits += T(S, pairs) > crit
    pw[f] = hits / 200
out["power"] = pw; print("power", pw, "null", out["null"], flush=True)
if pw[0.5] >= 0.8:
    for tag, drop in (("primary_seen_dropped", True), ("with_seen", False)):
        S = sets(drop); nl = null(S, np.random.default_rng(11)); t = float(T(S, pairs))
        out[tag] = dict(T=t, p=float((1 + (nl >= t).sum()) / (1 + len(nl))), null_mean=float(nl.mean()), null_sd=float(nl.std()),
                        per_pair=[[a, b, len(S[a] & S[b])] for a, b in pairs])
        print(tag, {k: v for k, v in out[tag].items() if k != "per_pair"}, flush=True)
else:
    out["verdict"] = "insufficient material (power at f = 0.5 below 0.8)"; print(out["verdict"])
json.dump(out, open(R / "reports/grounding_pharma.json", "w"), indent=1, default=str)
