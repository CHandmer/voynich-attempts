"""Descriptive (2026-12-10, Casey: which languages have the freest word order?). For each Bible translation and the VMS:
excess MI between adjacent words (top-50 words, rest = OTHER) over a within-line shuffle. Texts cut to VMS line lengths, ~29k pairs.
-> reports/wordorder_bibles.json"""
import sys, json, random, collections, math, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings")]
import plural_doubling as PD, repeat_by_word as RB, alpha_numerals as AN
R = RB.R
def mi(lines, top):
    c = collections.Counter(); a = collections.Counter(); b = collections.Counter(); n = 0
    for l in lines:
        m = [w if w in top else "_" for w in l]
        for x, y in zip(m, m[1:]): c[(x, y)] += 1; a[x] += 1; b[y] += 1; n += 1
    return sum(k / n * math.log2(k * n / (a[x] * b[y])) for (x, y), k in c.items())
def excess(lines, seed=0, S=5):
    freq = collections.Counter(w for l in lines for w in l); top = {w for w, _ in freq.most_common(50)}
    rng = random.Random(seed); base = sum(mi([rng.sample(l, len(l)) for l in lines], top) for _ in range(S)) / S
    return round(mi(lines, top) - base, 4), round(sum(freq[w] for w in top) / sum(freq.values()), 3)
LL, LP = PD.vms_dist(); out = {}
for name, path in [("VMS ZL", "data/raw/ZL3b-n.txt"), ("VMS Takahashi", "data/raw/IT2a-n.txt")]:
    out[name] = excess([l for p in RB.load(R / path).values() for l in p])
for f in sorted((R / "data/corpora/bible/raw").glob("*.xml")):
    if f.stem in ("Chinese", "Japanese", "Thai", "Vietnamese"): continue
    toks = PD.words_of(AN.bible(f.stem))
    if len(toks) < 40000: continue
    pages = PD.trim(PD.cut(toks[:60000], random.Random(1), LL, LP)); out[f.stem] = excess([l for p in pages for l in p])
for k in ("lat_med_herbal", "gmh", "oci_old", "enm", "grc", "ces_old_prose", "spa_old", "fro", "non", "nah"):
    try:
        toks = PD.words_of(open(R / f"data/corpora/medieval/{k}.txt", encoding="utf-8", errors="replace").read())
        if len(toks) >= 40000: pages = PD.trim(PD.cut(toks[:60000], random.Random(1), LL, LP)); out["medieval:" + k] = excess([l for p in pages for l in p])
    except Exception as e: print(k, e)
json.dump(out, open(R / "reports/wordorder_bibles.json", "w"), indent=1)
rank = sorted(out.items(), key=lambda kv: kv[1][0])
for i, (k, v) in enumerate(rank): print(f"{i+1:3} {k:26} excessMI {v[0]:.4f}  top50 share {v[1]}")
