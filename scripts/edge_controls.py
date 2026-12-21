"""Pre-registered (NOTES 2026-11-23): matched-null and wrong-edit controls for edge-strip v3 at line start. -> data/out_edge_controls.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
from edge_strip import BG, interior_pairs
def run(pages, seed=0):
    tr, te = pages[0::2], pages[1::2]; trl = [l for _, ls in tr for l in ls]
    a_, b_ = [l for i, (_, ls) in enumerate(tr) if i % 2 == 0 for l in ls], [l for i, (_, ls) in enumerate(tr) if i % 2 == 1 for l in ls]
    def cv(d):
        m = BG(interior_pairs(a_), [w for l in a_ for w in l[1:-1]], d); tp = interior_pairs(b_); return sum(math.log2(m.p(x, y)) - math.log2(m.pu(y)) for x, y in tp) / len(tp)
    d = max((0.75, 0.85, 0.9, 0.95, 0.97, 0.99), key=cv); uni = [w for l in trl for w in l[1:-1]]; m = BG(interior_pairs(trl), uni, d); att = set(uni); cnt = collections.Counter(uni)
    ab = sorted(set("".join(att)))
    def near(w):
        c = set()
        for i in range(len(w) + 1):
            for ch in ab: c.add(w[:i] + ch + w[i:])
            if i < len(w):
                c.add(w[:i] + w[i + 1:])
                for ch in ab: c.add(w[:i] + ch + w[i + 1:])
        c.discard(w); c = [x for x in c if x in att]; return max(c, key=lambda x: (cnt[x], x)) if c else w
    sf = lambda w: w[1:] if len(w) > 1 and w[1:] in att else w; sl = lambda w: w[:-1] if len(w) > 1 and w[:-1] in att else w
    g = lambda a, b: math.log2(m.p(a, b)) - math.log2(m.pu(b)); rows = []
    for _, ls in te:
        r = collections.Counter()
        for l in ls:
            if len(l) < 4: continue
            a, b = l[0], l[1]; r["e"] += g(sf(a), b) - g(a, b); r["w"] += g(sl(a), b) - g(a, b); r["y"] += g(near(a), b) - g(a, b); r["n"] += 1
            for j in range(1, len(l) - 2):
                a, b = l[j], l[j + 1]
                if a not in m.c: r["m"] += g(sf(a), b) - g(a, b); r["mn"] += 1
        rows.append(r)
    def st(rs):
        S = collections.Counter()
        for x in rs: S.update(x)
        e, w, y, mm = S["e"] / S["n"], S["w"] / S["n"], S["y"] / S["n"], S["m"] / max(S["mn"], 1)
        return dict(d_edge=e, d_wrong=w, d_any=y, d_matched=mm, edge_minus_matched=e - mm, edge_minus_wrong=e - w)
    est = st(rows); est["n_matched"] = int(sum(x["mn"] for x in rows)); est["d"] = d; rng = random.Random(seed); bs = [st([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(500)]
    for k in ("edge_minus_matched", "edge_minus_wrong"): est[k + "_ci"] = [float(np.percentile([b[k] for b in bs], 5)), float(np.percentile([b[k] for b in bs], 95))]
    return est
if __name__ == "__main__":
    from ivtff_parser import RAW_DIR, parse_ivtff
    import genre_wordorder as GW, edge_strip as ES
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    res = {"planted Latin, edges edited": run(ES.planted(True)), "VMS ZL": run([(f.folio_id, [l.words for l in f.loci if l.locus_type == "P" and l.words]) for f in ZL]), "VMS own OCR": run(list(GW.OWN.items()))}
    for nm, r in res.items():
        print(f"{nm:28s} d_edge {r['d_edge']:+.3f} d_matched {r['d_matched']:+.3f} (n {r['n_matched']}) d_wrong {r['d_wrong']:+.3f} d_any {r['d_any']:+.3f} | edge-matched {r['edge_minus_matched']:+.3f} {np.round(r['edge_minus_matched_ci'],3)} edge-wrong {r['edge_minus_wrong']:+.3f} {np.round(r['edge_minus_wrong_ci'],3)}")
    sp = all(res[n][k + "_ci"][0] > 0 for n in ("VMS ZL", "VMS own OCR") for k in ("edge_minus_matched", "edge_minus_wrong"))
    res["verdict"] = "the line-start first glyph is special" if sp else "line-initial words behave like their one-edit neighbours; no first-glyph-specific effect"
    print(res["verdict"]); json.dump(res, open(R / "data/out_edge_controls.json", "w"), indent=1, default=float)
