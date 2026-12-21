"""Pre-registered (NOTES 2026-11-23): held-out bigram gain across pages vs within pages, VMS vs controls, planted global/local gate. -> data/out_pair_transfer.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
G = pathlib.Path("-gemini/collab/gemini"); R = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
from edge_strip import BG
def ipairs(lines): return [(l[j], l[j + 1]) for l in lines for j in range(1, len(l) - 2)]
def fitd(lines):
    a, b = lines[0::2], lines[1::2]
    def cv(d):
        m = BG(ipairs(a), [w for l in a for w in l[1:-1]], d); tp = ipairs(b); return sum(math.log2(m.p(x, y)) - math.log2(m.pu(y)) for x, y in tp) / max(len(tp), 1)
    return max((0.75, 0.85, 0.9, 0.95, 0.97, 0.99), key=cv)
def gain(train_lines, test_units, vocab, seed=0):
    """test_units: list of line-lists (one per test page). Returns point gain and CI."""
    if vocab == "C":
        top = {w for w, _ in collections.Counter(w for l in train_lines for w in l[1:-1]).most_common(50)}; f = lambda w: w if w in top else "_"
        train_lines = [[f(w) for w in l] for l in train_lines]; test_units = [[[f(w) for w in l] for l in u] for u in test_units]
    d = fitd(train_lines); m = BG(ipairs(train_lines), [w for l in train_lines for w in l[1:-1]], d)
    per = []
    for u in test_units:
        tp = ipairs(u); per.append((sum(math.log2(m.p(x, y)) - math.log2(m.pu(y)) for x, y in tp), len(tp)))
    per = [p for p in per if p[1]]; tot = lambda ps: sum(p[0] for p in ps) / sum(p[1] for p in ps); rng = random.Random(seed)
    bs = [tot([per[rng.randrange(len(per))] for _ in per]) for _ in range(500)]
    return dict(gain=tot(per), ci=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], d=d)
def analyse(name, pages):
    """pages: list of line-lists."""
    pages = [p for p in pages if p]; out = {"name": name}
    for V in ("C", "W"):
        a = gain([l for p in pages[0::2] for l in p], pages[1::2], V)
        b = gain([l for p in pages for l in p[0::2]], [p[1::2] for p in pages], V)
        out[V] = dict(across=a, within=b)
    return out
def planted_local(sizes, seed=0):
    rng = np.random.default_rng(seed); K = 51; pages = []
    base = np.sort(rng.dirichlet(np.ones(K) * 0.3))[::-1]
    for nl, ll in sizes:
        T = rng.dirichlet(np.ones(K) * 0.05, size=K) * 0.5 + 0.5 * base; T /= T.sum(1, keepdims=True); x = rng.choice(K, p=base); pg = []
        for L in ll:
            ln = []
            for _ in range(L):
                x = rng.choice(K, p=T[x]); ln.append(f"w{x}" if x < K - 1 else f"r{rng.integers(10**6)}")
            pg.append(ln)
        pages.append(pg)
    return pages
if __name__ == "__main__":
    import freq_align as F, genre_wordorder as GW, noneu_invariant as NE, key_invariant as KI
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    zlp = [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in ZL]; own = [GW.OWN[k] for k in sorted(GW.OWN)]
    def wrapped(words): return list(GW.wrap([words[:35000]], 0).values())
    C = F.M.corpora(10 ** 6); hk = next(k for k in C if "lat_med_herbal" in k)
    T = {"VMS ZL": zlp, "VMS own OCR": own, "Latin herbal": wrapped([w for l in F.chunk(F.GS.clean(C[hk])) for w in l])}
    for lg in ("Latin", "Italian", "German"): T[f"Bible {lg}"] = wrapped([w for l in F.bible_lines(lg) for w in l])
    rv = dict((n, L) for n, _, L in NE.sources() if n == "Sanskrit Rgveda")["Sanskrit Rgveda"]; T["Sanskrit Rgveda"] = list(KI.paginate(NE.cap("lines", rv)[1]).values())
    timm = [l.split() for l in open(R / "data/ext_timm/SelfCitationTextgenerator/SelfCitationTextgenerator-master/executable/generate/generated_text.txt") if not l.startswith("#") and l.strip()]
    T["Timm & Schinner shipped"] = [timm[i:i + 29] for i in range(0, len(timm), 29)]
    import p3_ruler as P3
    P3.setup(); sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF, P3.OBS, seed=42); T["Gemini generator (defaults)"] = [ls for _, _, ls in sp]
    rng = random.Random(0); T["[null] VMS ZL, words shuffled within page"] = []
    for p in zlp:
        ws = [w for l in p for w in l]; rng.shuffle(ws); i = 0; q = []
        for l in p: q.append(ws[i:i + len(l)]); i += len(l)
        T["[null] VMS ZL, words shuffled within page"].append(q)
    T["[planted] page-local Markov"] = planted_local([(len(p), [len(l) for l in p]) for p in zlp])
    res = {nm: analyse(nm, pg) for nm, pg in T.items()}
    A = [f for f in ZL if f.meta.get("L") == "A"]; B = [f for f in ZL if f.meta.get("L") == "B"]; lines = lambda fs: [[l.words for l in f.loci if l.locus_type == "P" and l.words] for f in fs]
    res["VMS A->B / B->A"] = {V: dict(A_to_B=gain([l for p in lines(A) for l in p], lines(B), V), B_to_A=gain([l for p in lines(B) for l in p], lines(A), V)) for V in ("C", "W")}
    for nm, r in res.items():
        if "->" in nm: print(nm, {V: {k: (round(v["gain"], 4), np.round(v["ci"], 4).tolist()) for k, v in r[V].items()} for V in r}); continue
        print(f"{nm[:42]:42s} " + " | ".join(f"{V}: across {r[V]['across']['gain']:+.4f} {np.round(r[V]['across']['ci'],4)} within {r[V]['within']['gain']:+.4f} {np.round(r[V]['within']['ci'],4)}" for V in ("C", "W")), flush=True)
    g1 = res["Latin herbal"]["C"]["across"]["ci"][0] > 0; pl = res["[planted] page-local Markov"]["C"]
    g2 = pl["within"]["ci"][0] > 0 and pl["across"]["ci"][1] < pl["within"]["ci"][0]; res["gate"] = dict(global_transfers=g1, local_detected=g2)
    for nm in ("VMS ZL", "VMS own OCR"):
        c = res[nm]["C"]; a, b = c["across"], c["within"]
        if not (g1 and g2): v = "void"
        elif b["ci"][0] > 0 and a["ci"][1] < b["ci"][0] and a["gain"] <= 0.5 * b["gain"]: v = "page-local"
        elif a["ci"][0] > 0 and a["gain"] >= 0.5 * b["gain"]: v = "global"
        else: v = f"intermediate (a/b = {a['gain'] / b['gain']:.2f})"
        res[nm]["verdict"] = v; print(nm, "->", v)
    print("gate", res["gate"]); json.dump(res, open(R / "data/out_pair_transfer.json", "w"), indent=1, default=float)
