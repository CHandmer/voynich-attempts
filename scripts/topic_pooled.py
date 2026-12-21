"""Pre-registered (NOTES 2026-11-23, ledger Q3 / programme P1): pooled, block-stratified, form-unrelated topic test with power at VMS block sizes.
Does a page's top half predict which form-unrelated words appear in its bottom half, beyond a nearby page of the same block (hand + section)?
-> data/out_topic_pooled.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
from rapidfuzz.distance import Levenshtein as LV
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
META = {str(p["i"]).zfill(3): p for p in json.load(open(R / "site/data/pages.json"))}
MINW, NNULL, NEAR = 60, 5, 3
def unrel(a, b): d = LV.distance(a, b); return d >= 3 and d / max(len(a), len(b)) > 0.5
def look(a, b): d = LV.distance(a, b); return d <= 1 or d / max(len(a), len(b)) <= 0.35
def analyse(folios, seed=0, near=NEAR, cap=500):
    """folios: list of (block, words) in page order. Returns per-folio (auc_real - auc_null)."""
    rng = random.Random(seed); n = len(folios); sets = [{w for w in ws if len(w) >= 4} for _, ws in folios]
    df = collections.Counter(w for s in sets for w in s); elig = [w for w, c in df.most_common() if 3 <= c <= 0.75 * n]; vocab = elig[:cap]; vs = set(vocab)
    UN = {(a, b): unrel(a, b) for i, a in enumerate(vocab) for b in vocab[i + 1:]}; un = lambda a, b: UN.get((a, b), UN.get((b, a), False))
    co = collections.Counter()
    for s in sets:
        sv = sorted(s & vs)
        for i in range(len(sv)):
            for j in range(i + 1, len(sv)): co[sv[i], sv[j]] += 1
    byblock = collections.defaultdict(list)
    for i, (b, _) in enumerate(folios): byblock[b].append(i)
    diffs = []; blk = []
    for i, (b, ws) in enumerate(folios):
        mates = [j for j in byblock[b] if j != i and (near is None or abs(byblock[b].index(j) - byblock[b].index(i)) <= near)]
        if not mates: continue
        # leave-one-out PMI: remove folio i's own co-occurrences
        si = sets[i] & vs; N = n - 1
        def pmi(u, v):
            c = co.get((u, v) if u < v else (v, u), 0) - (u in si and v in si); du = df[u] - (u in si); dv = df[v] - (v in si)
            return math.log2(((c + 1) / (N + 2)) / (((du + 1) / (N + 2)) * ((dv + 1) / (N + 2))))
        mid = len(ws) // 2; T = {w for w in ws[:mid] if len(w) >= 4}; B = {w for w in ws[mid:] if len(w) >= 4}
        cands = [v for v in vocab if v not in T and not any(look(u, v) for u in T)]
        y = [v in B for v in cands]
        if sum(y) < 2 or len(y) - sum(y) < 10: continue
        def auc(Tset):
            Tv = [u for u in Tset if u in vs]
            if len(Tv) < 3: return None
            sc = []
            for v in cands:
                p = sorted((pmi(u, v) for u in Tv if u != v and un(u, v)), reverse=True)[:8]; sc.append(float(np.mean(p)) if p else 0.0)
            return roc_auc_score(y, sc)
        a = auc(T)
        if a is None: continue
        nulls = []
        for j in rng.sample(mates, min(NNULL, len(mates))):
            wj = folios[j][1]; x = auc({w for w in wj[: len(wj) // 2] if len(w) >= 4})
            if x is not None: nulls.append(x)
        if nulls: diffs.append(a - float(np.mean(nulls))); blk.append(b)
    info = dict(eligible=len(elig), vocab=len(vocab), df_min_used=df[vocab[-1]] if vocab else None, by_block={b: [float(np.mean([d for d, bb in zip(diffs, blk) if bb == b])), sum(bb == b for bb in blk)] for b in set(blk)})
    if len(diffs) < 10: return dict(n=len(diffs), lift=None, p=None, **info)
    return dict(n=len(diffs), lift=float(np.mean(diffs)), p=float(wilcoxon(diffs, alternative="greater").pvalue), **info)
def vms_folios():
    from genre_wordorder import OWN
    out = []
    for k in sorted(OWN):
        m = META.get(k, {}); ws = [w for l in OWN[k] for w in l]
        if len(ws) >= MINW and m.get("hand") and m.get("section"): out.append((f"{m.get('hand')}|{m.get('section')}|{m.get('lang')}", ws))
    keep = {b for b, c in collections.Counter(b for b, _ in out).items() if c >= 4}
    return [x for x in out if x[0] in keep]
def mimic(words, shape, off):
    """same block structure as the VMS: per block, consecutive pseudo-folios of that block's word counts; each block from its own region."""
    out, pos = [], (off * 7919) % len(words)
    for b, n in shape:
        if pos + n > len(words): pos = 0
        out.append((b, words[pos: pos + n])); pos += n
    return out
def codebook(words, vms_types, seed):
    """deterministic word -> VMS-shaped codeword, matched by frequency rank: topic preserved, forms look like the VMS (many look-alike codewords)."""
    rng = random.Random(seed); ty = [w for w, _ in collections.Counter(words).most_common()]; vt = list(vms_types)
    m = {w: vt[i] if i < len(vt) else vt[rng.randrange(len(vt))] + "o" * (1 + i // len(vt)) for i, w in enumerate(ty)}
    return [m[w] for w in words]
def variant(words, vms_types, seed, lam=0.3):
    """codebook plus random one-glyph spelling variants (prob lam per token): Voynich-like form scatter."""
    rng = random.Random(seed); cw = codebook(words, vms_types, seed); al = "acdehiklnoqrsty"; out = []
    for w in cw:
        if rng.random() < lam and len(w) > 2:
            i = rng.randrange(len(w)); w = w[:i] + rng.choice(al) + w[i + 1:]
        out.append(w)
    return out
def job(a):
    name, words, shape, off = a; return name, off, analyse(mimic(words, shape, off), seed=off)
ENTRY = {"Latin herbal (Macer)": "data/corpora/medieval/lat_med_herbal.txt", "English simples": "data/corpora/genre/eng_simples.txt", "Greek Dioscorides": "data/corpora/medieval/grc.txt"}
def entries(path):
    import re, multilang_stats as M
    t = (R / path).read_text(encoding="utf-8", errors="ignore"); return [w for w in (M.norm_words(x) for x in re.split(r"\n\s*\n", t)) if len(w) >= MINW]
def mimic_entries(E, shape, off):
    """one real entry per folio, in the VMS block structure; an entry longer than the VMS folio is cut to that length."""
    out = []; k = off * 13
    for b, n in shape:
        if len(out) >= len(E): break
        e = E[k % len(E)]; k += 1; out.append((b, e[:n]))
    return out
def job2(a):
    name, kind, words, shape, off, near = a
    F = mimic_entries(words, shape, off) if kind == "entries" else mimic(words, shape, off)
    return name, off, analyse(F, seed=off, near=near)
def main2():
    """v2 (registered after the v1 VOID): entry-structured controls, random same-block null; the +-3 null is secondary."""
    from genre_wordorder import OWN
    V = vms_folios(); shape = [(b, len(ws)) for b, ws in V]
    vt = [w for w, _ in collections.Counter(w for v in OWN.values() for l in v for w in l).most_common()]
    E = {k: entries(p) for k, p in ENTRY.items()}; mac = E["Latin herbal (Macer)"]
    def cw(fn): flat = [w for e in mac for w in e]; c = fn(flat, vt, 1); out, i = [], 0
    def code_entries(fn):
        flat = [w for e in mac for w in e]; c = fn(flat, vt, 1); out, i = [], 0
        for e in mac: out.append(c[i: i + len(e)]); i += len(e)
        return out
    texts = {"[planted] Macer, VMS-shaped codebook + spelling variants": code_entries(variant), "[planted] Macer, VMS-shaped codebook": code_entries(codebook)}
    texts.update({f"[plain] {k}": e for k, e in E.items()})
    out = {"version": 2, "controls": {}}
    for near, tag in ((None, "random same-block null (primary)"), (NEAR, "+-3 same-block null (secondary)")):
        jobs = [(nm, "entries", e, shape, off, near) for nm, e in texts.items() for off in range(10)]
        with ProcessPoolExecutor(8) as ex: fv = ex.submit(analyse, V, 0, near); res = list(ex.map(job2, jobs)); v = fv.result()
        out[tag] = {"vms": v, "controls": {}}
        print(f"\n== {tag}\nVMS pooled within-block lift {v['lift']:+.4f}  p {v['p']:.4g}  (n folios {v['n']})")
        for nm in texts:
            rs = [r for n_, o, r in res if n_ == nm and r["lift"] is not None]; L = [r["lift"] for r in rs]; pw = float(np.mean([r["p"] < 0.05 for r in rs]))
            out[tag]["controls"][nm] = dict(lifts=L, power=pw, mean=float(np.mean(L)), p5=float(np.percentile(L, 5)), n=float(np.mean([r["n"] for r in rs])))
            print(f"{nm:58s} lift {np.mean(L):+.4f} (5th pct {np.percentile(L, 5):+.4f})  power {pw:.1f}  n {np.mean([r['n'] for r in rs]):.0f}", flush=True)
    P = out["random same-block null (primary)"]; pl = P["controls"]["[planted] Macer, VMS-shaped codebook + spelling variants"]; v = P["vms"]
    valid = pl["power"] >= 0.9
    call = ("VOID" if not valid else "Q3 YES (form-unrelated topic present)" if v["p"] < 0.01 else
            "Q3 NO at power (VMS below planted 5th percentile)" if v["p"] > 0.05 and v["lift"] < pl["p5"] else "INCONCLUSIVE")
    out["valid"], out["call"] = valid, call; print("\nCALL (v2):", call)
    json.dump(out, open(D / "out_topic_pooled_v2.json", "w"), indent=1)
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "v2": main2(); sys.exit()
if __name__ == "__main__":
    import multilang_stats as M, ga_scheme as GS
    V = vms_folios(); shape = [(b, len(ws)) for b, ws in V]
    print("VMS blocks:", dict(collections.Counter(b for b, _ in V)), "folios", len(V), "words", sum(n for _, n in shape), flush=True)
    C = M.corpora(10 ** 6)
    from genre_wordorder import OWN
    vtypes = [w for w, _ in collections.Counter(w for v in OWN.values() for l in v for w in l).most_common()]
    herb = GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"])
    texts = {"[planted] Latin herbal, VMS-shaped codebook": codebook(herb, vtypes, 1), "[planted] Latin herbal, codebook + spelling variants": variant(herb, vtypes, 1),
             "[plain] Latin herbal": herb}
    for k in ("Italian (Dante)", "Middle High German (gmh)", "Middle English (enm)", "Classical Arabic (ara_cla)", "Hebrew (medieval, Rabbinic) (heb_med)", "Old Catalan (cat_med)"):
        texts["[plain] " + k] = C[k]
    jobs = [(nm, w, shape, off) for nm, w in texts.items() for off in range(10)]
    with ProcessPoolExecutor(8) as ex:
        fv = ex.submit(analyse, V, 0); res = list(ex.map(job, jobs)); v = fv.result()
    out = {"vms": v, "shape": shape, "controls": {}}
    print(f"\nVMS pooled within-block lift {v['lift']:+.4f}  p {v['p']:.4g}  (n folios {v['n']})")
    for nm in texts:
        rs = [r for n_, o, r in res if n_ == nm and r["lift"] is not None]; L = [r["lift"] for r in rs]; pw = float(np.mean([r["p"] < 0.05 for r in rs]))
        out["controls"][nm] = dict(lifts=L, power=pw, mean=float(np.mean(L)), p5=float(np.percentile(L, 5)))
        print(f"{nm:52s} lift {np.mean(L):+.4f} (5th pct {np.percentile(L, 5):+.4f})  power {pw:.1f}  n {np.mean([r['n'] for r in rs]):.0f}", flush=True)
    pl = out["controls"]["[planted] Latin herbal, codebook + spelling variants"]; valid = pl["power"] >= 0.9
    call = ("VOID" if not valid else "Q3 YES (form-unrelated topic present)" if v["p"] < 0.01 else
            "Q3 NO at power (VMS below planted 5th percentile)" if v["p"] > 0.05 and v["lift"] < pl["p5"] else "INCONCLUSIVE")
    out["valid"], out["call"] = valid, call; print("\nCALL:", call)
    json.dump(out, open(D / "out_topic_pooled.json", "w"), indent=1)
