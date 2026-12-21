"""Zodiac control (pre-registration in NOTES, power first). Does any word recur on one zodiac canvas and nowhere else on the zodiac canvases more
than general page-local repetition predicts? Units: the 8 zodiac canvases (126-133); words = own-OCR fragments + rotated-text OCR, >= 4 glyphs.
T(set of pages) = number of word types occurring >= 2 times on exactly one page of the set and 0 times on the others.
Excess E = T_obs / mean T under token permutation across the pages of the set (sizes kept). Reference: 400 random sets of 8 non-zodiac canvases
(>= 113, same OCR sources), each page subsampled (contiguous run) to the token count of the matching zodiac canvas. Statistic: rank of the zodiac E
in the reference distribution. Power: plant a canvas-specific word k times per canvas with OCR noise (each copy mutated by one edit with prob 0.3).
-> data/out_zodiac_names.json"""
import sys, json, re, glob, random, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
P = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}; own = json.load(open(D / "ocr/own_transcription.json"))
def words(i):
    ws = [w for _, t in own.get(f"{i:03d}", []) for w in re.split(r"[.\s,]+", t)]
    f = D / f"ocr/rotated/{i:03d}.json"
    if f.exists(): ws += [w for r in json.load(open(f)) for w in re.split(r"[.\s,]+", r["text"])]
    return [w for w in ws if len(w) >= 4 and "?" not in w]
Z = [i for i in sorted(P) if P[i].get("section") == "zodiac"]
REF = [i for i in sorted(P) if i >= 113 and P[i].get("section") not in ("zodiac", None) and (D / f"ocr/rotated/{i:03d}.json").exists()]
WZ = {i: words(i) for i in Z}; WR = {i: words(i) for i in REF}
def T(pages):
    c = [Counter(p) for p in pages]; tot = Counter(); [tot.update(x) for x in c]
    return sum(1 for x in c for w, n in x.items() if n >= 2 and tot[w] == n)
def E(pages, rng, nperm=60):
    flat = [w for p in pages for w in p]; sizes = [len(p) for p in pages]; null = []
    for _ in range(nperm):
        rng.shuffle(flat); k = 0; q = []
        for s in sizes: q.append(flat[k:k + s]); k += s
        null.append(T(q))
    return T(pages) / max(np.mean(null), 0.5)
def ref_dist(rng, n=400):
    sizes = [len(WZ[i]) for i in Z]; big = [i for i in REF if len(WR[i]) >= min(sizes)]; out = []
    for _ in range(n):
        pick = rng.sample(big, 8); pages = []
        for i, s in zip(pick, sizes):
            w = WR[i]; s = min(s, len(w)); a = rng.randrange(len(w) - s + 1); pages.append(w[a:a + s])
        out.append(E(pages, rng))
    return np.array(out)
ALPH = "acdeghiklmnopqrsty"
def noisy(w, rng):
    if rng.random() > 0.3: return w
    j = rng.randrange(len(w)); return w[:j] + rng.choice(ALPH) + w[j + 1:]
if __name__ == "__main__":
    rng = random.Random(0); out = dict(tokens={i: len(WZ[i]) for i in Z}, ref_pages=len(REF))
    print("zodiac tokens", out["tokens"], "reference canvases", len(REF))
    ref = ref_dist(rng); out["ref_E"] = [float(ref.mean()), float(ref.std())]; print("reference E", ref.mean().round(3), "+-", ref.std().round(3))
    pool = [w for i in REF for w in WR[i] if len(w) >= 5]
    if "--power" in sys.argv:
        # plant into a fresh reference-like set (real non-zodiac pages cut to zodiac sizes: natural local repetition, no names)
        sizes = [len(WZ[i]) for i in Z]; big = [i for i in REF if len(WR[i]) >= min(sizes)]
        for k in (0, 2, 3, 5):
            hits = []
            for rep in range(40):
                pages = []
                for i, s in zip(rng.sample(big, 8), sizes):
                    w = WR[i]; s = min(s, len(w)); a = rng.randrange(len(w) - s + 1); p = list(w[a:a + s]); name = rng.choice(pool) + rng.choice(["", "y", "dy"])
                    for _ in range(k): p[rng.randrange(len(p))] = noisy(name, rng)
                    pages.append(p)
                e = E(pages, rng); hits.append(np.mean(ref >= e) < 0.05)
            out[f"power_k{k}"] = float(np.mean(hits)); print(f"planted name x{k} per canvas: power {np.mean(hits):.2f}", flush=True)
    if "--real" in sys.argv:
        e = E([WZ[i] for i in Z], rng); p = (1 + np.sum(ref >= e)) / (1 + len(ref)); out["real"] = dict(E=float(e), p=float(p))
        c = [Counter(WZ[i]) for i in Z]; tot = Counter(); [tot.update(x) for x in c]
        out["confined"] = {f"{i} {P[i]['label']}": sorted([w for w, n in x.items() if n >= 2 and tot[w] == n], key=lambda w: -x[w]) for i, x in zip(Z, c)}
        print("zodiac E", round(e, 3), "p", round(p, 4)); print(out["confined"])
    if "--within" in sys.argv:
        # POST-HOC (advisor): like-for-like null within the zodiac set; power by planting into token-shuffled zodiac canvases; alpha 0.01 (registered)
        def pval(pages, nperm=300):
            t = T(pages); flat = [w for p in pages for w in p]; sizes = [len(p) for p in pages]; null = []
            for _ in range(nperm):
                rng.shuffle(flat); k = 0; q = []
                for s_ in sizes: q.append(flat[k:k + s_]); k += s_
                null.append(T(q))
            return (1 + sum(x >= t for x in null)) / (nperm + 1), t, float(np.mean(null))
        for k in (0, 2, 3, 5):
            ps = []
            for rep in range(40):
                flat = [w for i in Z for w in WZ[i]]; rng.shuffle(flat); pages = []; j = 0
                for i in Z:
                    p_ = flat[j:j + len(WZ[i])]; j += len(WZ[i]); name = rng.choice(pool) + rng.choice(["", "y", "dy"])
                    for _ in range(k): p_[rng.randrange(len(p_))] = noisy(name, rng)
                    pages.append(p_)
                ps.append(pval(pages)[0])
            out[f"within_power_k{k}"] = float(np.mean(np.array(ps) < 0.01)); print(f"within-zodiac null, name x{k}: power at 0.01 = {out[f'within_power_k{k}']:.2f}", flush=True)
        pr, t, m = pval([WZ[i] for i in Z], 2000); out["within_real"] = dict(p=pr, T=t, null_mean=m); print("real: T", t, "null mean", round(m, 2), "p", round(pr, 4))
        # registered-design power at 0.01 for the record
    json.dump(out, open(D / "out_zodiac_names.json", "w"), indent=1)
