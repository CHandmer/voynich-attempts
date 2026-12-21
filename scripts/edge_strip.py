"""Pre-registered (NOTES 2026-11-23): are line-edge words interior words plus one glyph? Bigram gain with/without stripping, planted Latin gate.
-> data/out_edge_strip.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
class BG:
    def __init__(s, pairs, uni, d=0.75):
        s.d = d
        s.u = collections.Counter(uni); s.N = sum(s.u.values()); s.V = len(s.u) + 1
        s.c = collections.defaultdict(collections.Counter)
        for a, b in pairs: s.c[a][b] += 1
    def pu(s, b): return (s.u[b] + 0.5) / (s.N + 0.5 * s.V)
    def p(s, a, b):                              # v2: interpolated absolute discounting, d = 0.75
        c = s.c.get(a)
        if not c: return s.pu(b)
        n = sum(c.values()); t = len(c); return max(c[b] - s.d, 0) / n + s.d * t / n * s.pu(b)
def pages_split(pages):            # pages: list of (id, lines) in manuscript order
    return pages[0::2], pages[1::2]
def interior_pairs(lines):  return [(l[j], l[j + 1]) for l in lines for j in range(1, len(l) - 2)]
def run(pages, seed=0):
    tr, te = pages_split(pages); trl = [l for _, ls in tr for l in ls]
    a_, b_ = [l for i, (_, ls) in enumerate(tr) if i % 2 == 0 for l in ls], [l for i, (_, ls) in enumerate(tr) if i % 2 == 1 for l in ls]
    def cv(d):
        m = BG(interior_pairs(a_), [w for l in a_ for w in l[1:-1]], d); tp = interior_pairs(b_); return sum(math.log2(m.p(x, y)) - math.log2(m.pu(y)) for x, y in tp) / len(tp)
    D_ = max((0.75, 0.85, 0.9, 0.95, 0.97, 0.99), key=cv)
    uni = [w for l in trl for w in l[1:-1]]; fw = BG(interior_pairs(trl), uni, D_)
    bw = BG([(b, a) for a, b in interior_pairs(trl)], uni)                   # backward model: P(prev | next) not needed; end test uses forward
    att = set(uni)
    sf = lambda w: w[1:] if len(w) > 1 and w[1:] in att else w; sl = lambda w: w[:-1] if len(w) > 1 and w[:-1] in att else w
    rows = []                                                                   # per test folio: sums for each quantity
    for _, ls in te:
        r = collections.defaultdict(float)
        for l in ls:
            if len(l) < 4: continue
            a, b = l[0], l[1]; lu = math.log2(fw.pu(b))
            r["s_raw"] += math.log2(fw.p(a, b)) - lu; r["s_str"] += math.log2(fw.p(sf(a), b)) - lu; r["s_n"] += 1
            for j in range(1, len(l) - 2):
                a, b = l[j], l[j + 1]; lu = math.log2(fw.pu(b))
                r["i_raw"] += math.log2(fw.p(a, b)) - lu; r["i_str"] += math.log2(fw.p(sf(a), b)) - lu; r["i_n"] += 1
                a2, b2 = l[j], sl(l[j + 1]); lu2 = math.log2(fw.pu(b2)); r["ie_raw"] += math.log2(fw.p(a, b)) - lu; r["ie_str"] += math.log2(fw.p(a2, b2)) - lu2; r["ie_n"] += 1
            a, b = l[-2], l[-1]; lu = math.log2(fw.pu(b)); b2 = sl(b); lu2 = math.log2(fw.pu(b2))
            r["e_raw"] += math.log2(fw.p(a, b)) - lu; r["e_str"] += math.log2(fw.p(a, b2)) - lu2; r["e_n"] += 1
        rows.append(r)
    def stat(rs):
        S = collections.Counter()
        for r in rs: S.update(r)
        g = lambda k: S[k] / max(S[k[0] + "_n" if k[0] in "sie" and not k.startswith("ie") else "ie_n"], 1)
        de = (S["s_str"] - S["s_raw"]) / S["s_n"]; di = (S["i_str"] - S["i_raw"]) / S["i_n"]
        dee = (S["e_str"] - S["e_raw"]) / S["e_n"]; die = (S["ie_str"] - S["ie_raw"]) / S["ie_n"]
        return dict(start_gain_raw=S["s_raw"] / S["s_n"], start_gain_strip=S["s_str"] / S["s_n"], int_gain=S["i_raw"] / S["i_n"], D_start=de - di, d_edge_start=de, d_int_start=di,
                    end_gain_raw=S["e_raw"] / S["e_n"], end_gain_strip=S["e_str"] / S["e_n"], D_end=dee - die, d_edge_end=dee, d_int_end=die)
    est = stat(rows); est['d'] = D_; rng = random.Random(seed); bs = [stat([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(500)]
    for k in ("D_start", "D_end"): est[k + "_ci"] = [float(np.percentile([b[k] for b in bs], 5)), float(np.percentile([b[k] for b in bs], 95))]
    return est
def planted(edit, seed=0):
    import freq_align as F, genre_wordorder as GW
    C = F.M.corpora(10 ** 6); k = next(k for k in C if "lat_med_herbal" in k); words = [w for l in F.chunk(F.GS.clean(C[k])) for w in l][:35000]
    pg = GW.wrap([words], seed); rng = random.Random(seed + 1); pre = rng.sample("abcdefghilmnoprstu", 4); suf = rng.sample("abcdefghilmnoprstu", 4)
    out = []
    for kk, ls in pg.items():
        if edit: ls = [[rng.choice(pre) + l[0]] + l[1:-1] + [l[-1] + rng.choice(suf)] if len(l) >= 2 else l for l in ls]
        out.append((kk, ls))
    return out
if __name__ == "__main__":
    res = {}
    for nm, pg in (("planted Latin, edges edited", planted(True)), ("Latin, untouched", planted(False))): res[nm] = run(pg)
    from ivtff_parser import RAW_DIR, parse_ivtff
    import genre_wordorder as GW
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    res["VMS ZL"] = run([(f.folio_id, [l.words for l in f.loci if l.locus_type == "P" and l.words]) for f in ZL]); res["VMS own OCR"] = run(list(GW.OWN.items()))
    for nm, r in res.items():
        print(f"{nm:28s} d {r['d']} start: gain raw {r['start_gain_raw']:+.3f} strip {r['start_gain_strip']:+.3f} (interior {r['int_gain']:+.3f}); d_edge {r['d_edge_start']:+.3f} d_int {r['d_int_start']:+.3f} D {r['D_start']:+.3f} CI {np.round(r['D_start_ci'],3)}"
              f" | end: raw {r['end_gain_raw']:+.3f} strip {r['end_gain_strip']:+.3f}; d_edge {r['d_edge_end']:+.3f} d_int {r['d_int_end']:+.3f} D {r['D_end']:+.3f} CI {np.round(r['D_end_ci'],3)}")
    P, U = res["planted Latin, edges edited"], res["Latin, untouched"]
    pre = all(res[n]["int_gain"] > 0 for n in res); gate = {k: pre and P[k + "_ci"][0] > 0 and U[k + "_ci"][0] <= 0 for k in ("D_start", "D_end")}; res["gate"] = gate; res["precondition"] = pre
    for nm in ("VMS ZL", "VMS own OCR"):
        res[nm]["verdict"] = {k: ("E supported" if res[nm][k + "_ci"][0] > 0 else "not supported") if gate[k] else "void" for k in ("D_start", "D_end")}
        print(nm, res[nm]["verdict"])
    print("gate", gate); json.dump(res, open(R / "data/out_edge_strip_v3.json", "w"), indent=1, default=float)
