"""Pre-registered (NOTES 2026-11-23, pair-transfer v2): page-local bigram information LG (page bigram interpolated with global, odd lines of the same page). -> data/out_pair_local.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
from edge_strip import BG
from pair_transfer import ipairs, fitd
def code(pages, V):
    if V == "W": return pages
    top = {w for w, _ in collections.Counter(w for p in pages for l in p[0::2] for w in l[1:-1]).most_common(50)}; f = lambda w: w if w in top else "_"
    return [[[f(w) for w in l] for l in p] for p in pages]
def lg(pages, V, seed=0):
    pages = [p for p in code(pages, V) if len(p) >= 2]; tr = [l for p in pages for l in p[0::2]]; d = fitd(tr)
    g = BG(ipairs(tr), [w for l in tr for w in l[1:-1]], d)
    def page_models(sel): return [collections.Counter(ipairs(sel(p))) for p in pages]
    def score(lam, PM, test_sel):
        per = []
        for p, pm in zip(pages, PM):
            ctx = collections.Counter(); 
            for (a, b), n in pm.items(): ctx[a] += n
            s = n_ = 0
            for a, b in ipairs(test_sel(p)):
                pg = g.p(a, b); pp = (pm[(a, b)] / ctx[a]) if ctx[a] else pg
                s += math.log2(lam * pp + (1 - lam) * pg) - math.log2(pg); n_ += 1
            if n_: per.append((s, n_))
        return per
    PMcv = page_models(lambda p: p[0::2][0::2]); lam = max((0.0, 0.1, 0.2, 0.3, 0.5), key=lambda L: sum(x[0] for x in score(L, PMcv, lambda p: p[0::2][1::2])))
    per = score(lam, page_models(lambda p: p[0::2]), lambda p: p[1::2]); tot = lambda ps: sum(x[0] for x in ps) / sum(x[1] for x in ps); rng = random.Random(seed)
    bs = [tot([per[rng.randrange(len(per))] for _ in per]) for _ in range(500)]
    return dict(LG=tot(per), ci=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], lam=lam, d=d)
if __name__ == "__main__":
    import pair_transfer as PT, freq_align as F, genre_wordorder as GW, noneu_invariant as NE, key_invariant as KI
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    zlp = [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL]; own = [GW.OWN[k] for k in sorted(GW.OWN)]
    def wrapped(words): return list(GW.wrap([words[:35000]], 0).values())
    C = F.M.corpora(10 ** 6); hk = next(k for k in C if "lat_med_herbal" in k)
    T = {"VMS ZL": zlp, "VMS own OCR": own, "Latin herbal": wrapped([w for l in F.chunk(F.GS.clean(C[hk])) for w in l])}
    for lg_ in ("Latin", "Italian", "German"): T[f"Bible {lg_}"] = wrapped([w for l in F.bible_lines(lg_) for w in l])
    rv = dict((n, L) for n, _, L in NE.sources() if n == "Sanskrit Rgveda")["Sanskrit Rgveda"]; T["Sanskrit Rgveda"] = list(KI.paginate(NE.cap("lines", rv)[1]).values())
    timm = [l.split() for l in open(R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    T["Timm & Schinner shipped"] = [timm[i:i + 29] for i in range(0, len(timm), 29)]
    import p3_ruler as P3
    P3.setup(); sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42); T["Gemini generator (defaults)"] = [ls for _, _, ls in sp]
    rng = random.Random(0); sh = []
    for p in zlp:
        ws = [w for l in p for w in l]; rng.shuffle(ws); i = 0; q = []
        for l in p: q.append(ws[i:i + len(l)]); i += len(l)
        sh.append(q)
    T["[null] VMS ZL, words shuffled within page"] = sh; T["[planted] page-local Markov"] = PT.planted_local([(len(p), [len(l) for l in p]) for p in zlp])
    res = {}
    for nm, pg in T.items():
        res[nm] = {V: lg(pg, V) for V in ("C", "W")}
        print(f"{nm[:42]:42s} " + " | ".join(f"{V}: LG {res[nm][V]['LG']:+.4f} {np.round(res[nm][V]['ci'],4)} lam {res[nm][V]['lam']}" for V in ("C", "W")), flush=True)
    gate = res["[planted] page-local Markov"]["C"]["ci"][0] > 0 and res["[null] VMS ZL, words shuffled within page"]["C"]["ci"][0] <= 0; res["gate"] = gate
    for nm in ("VMS ZL", "VMS own OCR"):
        res[nm]["verdict"] = ("page-local structure present" if res[nm]["C"]["ci"][0] > 0 else "none") if gate else "void"; print(nm, "->", res[nm]["verdict"])
    print("gate", gate); json.dump(res, open(R / "data/out_pair_local.json", "w"), indent=1, default=float)
