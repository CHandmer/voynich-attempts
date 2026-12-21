"""Pre-registered (NOTES 2026-11-22): are a line's first- and last-interior words coupled beyond the page vocabulary? -> data/out_line_coupling.json"""
import sys, json, math, random, collections, pathlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import glyph_inventory_entropy as GIE
from genre_wordorder import OWN
T1 = GIE.UNITS["T1"]
stem = lambda w: "".join(GIE.tok(w, T1)[1:]) or "#"
def mi(pairs):
    n = len(pairs); a = collections.Counter(x for x, _ in pairs); b = collections.Counter(y for _, y in pairs); j = collections.Counter(pairs)
    return sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in j.items())
def run(pages, name, f, nperm=1000):
    P = {pg: [l for l in ls if len(l) >= 6] for pg, ls in pages.items()}; P = {k: v for k, v in P.items() if len(v) >= 2}
    allw = [f(w) for ls in P.values() for l in ls for w in (l[1], l[-2])]; top = {w for w, _ in collections.Counter(allw).most_common(40)}
    c = lambda w: f(w) if f(w) in top else "OTHER"
    obs = mi([(c(l[1]), c(l[-2])) for ls in P.values() for l in ls]); rng = random.Random(0); null = []
    for _ in range(nperm):
        pr = []
        for ls in P.values():
            ends = [l[-2] for l in ls]; rng.shuffle(ends); pr += [(c(l[1]), c(e)) for l, e in zip(ls, ends)]
        null.append(mi(pr))
    q99 = float(np.percentile(null, 99)); m = float(np.mean(null))
    print(f"{name}: lines {sum(map(len, P.values()))}, MI {obs:.4f} vs null mean {m:.4f}, 99th {q99:.4f} -> excess {obs - m:+.4f} {'COUPLED' if obs > q99 else 'not coupled'}", flush=True)
    return dict(mi=obs, null_mean=m, null99=q99, coupled=obs > q99)
if __name__ == "__main__":
    out = {}
    for tag, f in (("stem", stem), ("word", lambda w: w)): out[f"VMS {tag}"] = run(OWN, f"VMS own OCR ({tag})", f)
    import ga_scheme as GS, multilang_stats as M
    C = M.corpora(10 ** 9); lens = [len(l) for v in OWN.values() for l in v]; rng = random.Random(1)
    for k in ("Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Italian (Dante)", "English (KJV)"):
        w = GS.clean(C[k])[:40000]; L, i = [], 0
        while i < len(w): n = rng.choice(lens); L.append(w[i:i + n]); i += n
        pages = {p: L[p * 25:(p + 1) * 25] for p in range(len(L) // 25)}
        for tag, f in (("stem", lambda x: x[1:] or "#"), ("word", lambda x: x)): out[f"{k[:20]} {tag}"] = run(pages, f"{k[:24]} ({tag})", f)
    json.dump(out, open(R / "data/out_line_coupling.json", "w"), indent=1)
