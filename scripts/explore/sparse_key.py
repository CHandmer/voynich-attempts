"""Registered 2026-12-11 (NOTES, "sparse-key marginal test"; Casey: a few known words amid noise). With k true seed words and every
other type blanked, does the true word for a further type outrank 30 frequency-matched decoys? -> reports/sparse_key.json"""
import os, sys, json, random, collections, math, pathlib, time
os.environ.setdefault("NE_NPERM", "2")
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE, climb as C
R = MD.R; KS = (0, 10, 30, 100); NT = 40; ND = 30; NBLK = 6; MINC = 10; MODE = "bracket"
PLANTS = [("fresh:ita", "Italian"), ("fresh:frm", "French"), ("fresh:enm", "English"), ("fresh:lat", "Latin")]

def shuffle(P, q):
    if not q: return P
    r7 = random.Random(7); return {k: [r7.sample(l, len(l)) if r7.random() < q else list(l) for l in ls] for k, ls in P.items()}

class PMI:
    def __init__(self, toks, vocab, W=10):
        vs = set(vocab); self.c1 = collections.Counter(); self.c2 = collections.Counter(); self.n = 0
        for i in range(0, len(toks) - W + 1, W):
            ws = sorted({w for w in toks[i:i + W] if w in vs}); self.n += 1
            for w in ws: self.c1[w] += 1
            for a in range(len(ws)):
                for b in range(a + 1, len(ws)): self.c2[(ws[a], ws[b])] += 1
    def __call__(self, a, b):
        if a == b: return 0.0
        k = (a, b) if a < b else (b, a)
        return math.log((self.c2[k] + 0.1) * self.n / ((self.c1[a] + 0.5) * (self.c1[b] + 0.5)))

def run(S, name, P, truth, lm, pmi, rng):
    fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
    types = [t for t, c in fc.most_common() if c >= 3]; pool = types[:100]   # amended before any run: test types need >= 3 fit tokens (>= 10 leaves none past rank 100 on small plants)
    cand_types = [t for t in types[100:] if truth.get(t) in lm.ix]
    test = [cand_types[i] for i in np.linspace(0, len(cand_types) - 1, min(NT, len(cand_types))).astype(int)]
    BL = [fit[i:i + NE.BLOCK] for i in range(0, len(fit) - NE.BLOCK + 1, NE.BLOCK)]; inb = collections.defaultdict(list)
    for j, b in enumerate(BL):
        for t in {t for l in b for t in l}: inb[t].append(j)
    res = {}; LLk = {}
    for k in KS:
        seed = {t: truth[t] for t in pool[:k]}; sw = set(seed.values()); items = []; index = []
        cands = {}
        for t in test:
            r0 = lm.ix[truth[t]]; near = sorted((x for x in range(len(lm.words)) if x != r0 and lm.words[x] not in sw), key=lambda x: abs(x - r0))[:ND]
            cands[t] = [truth[t]] + [lm.words[x] for x in near]
            bl = inb[t]; bl = [bl[i] for i in np.linspace(0, len(bl) - 1, min(NBLK, len(bl))).astype(int)]
            for ci, w in enumerate(cands[t]):
                key = dict(seed); key[t] = w
                for j in bl:
                    txt, spans, _ = NE.render(BL[j], key, MODE)[0]; items.append((txt, spans)); index.append((t, ci))
        t0 = time.time(); lps = C.batch_lps(S, items); ll = collections.defaultdict(float)
        for (t, ci), v in zip(index, lps): ll[(t, ci)] += v
        LLk[k] = ll
        co = {}
        for t in test:
            occ = [l for l in fit if t in l]
            for ci, w in enumerate(cands[t]): co[(t, ci)] = sum(pmi(w, seed[s]) for l in occ for s in l if s in seed and s != t)
        def frac(score):
            out = []
            for t in test:
                v = [score[(t, ci)] for ci in range(len(cands[t]))]; out.append((sum(x > v[0] for x in v[1:]) + 0.5 * sum(x == v[0] for x in v[1:])) / (len(v) - 1))
            return out
        res[k] = dict(LL=frac(ll), coocc=frac(co), ctx=frac({kk: ll[kk] - LLk[0][kk] for kk in ll}) if k else None, minutes=round((time.time() - t0) / 60, 1))
        print(name, k, {s: round(float(np.mean(v)), 3) for s, v in res[k].items() if isinstance(v, list)}, res[k]["minutes"], flush=True)
    return res

def summarise(fr, B=2000):
    x = np.array(fr); idx = np.random.default_rng(0).integers(0, len(x), (B, len(x))); m = x[idx].mean(1)
    return dict(mean=round(float(x.mean()), 3), ci=[round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)], top1=round(float(np.mean(x == 0)), 3), n=len(x))

if __name__ == "__main__" and os.environ.get("SK_V2"):
    pass
elif __name__ == "__main__":
    S = NE.Scorer(); out = {}; rng = random.Random(5); OUT = R / "reports/sparse_key.json"
    lms = {}
    def getlm(spec):
        if spec not in lms:
            lm = MD.LM(MD.lm_tokens(spec)); lms[spec] = (lm, PMI(MD.lm_tokens(spec), lm.words))
        return lms[spec]
    for q in (0.75, 0.0):
        for spec, ls in PLANTS:
            P, truth = MD.plant(spec, "one-to-one", 5); lm, pmi = getlm(ls)
            out[f"{spec} q={q}"] = run(S, f"{spec} q={q}", shuffle(P, q), truth, lm, pmi, rng); json.dump(out, open(OUT, "w"), indent=1)
        if q == 0.75:   # controls
            lm, pmi = getlm("Latin"); P = shuffle(MD.nulls_text("Dstream"), q); fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
            pt = {t: lm.words[min(i, len(lm.words) - 1)] for i, (t, _) in enumerate(fc.most_common())}
            out["N1 Dstream q=0.75"] = run(S, "N1 Dstream", P, pt, lm, pmi, rng); json.dump(out, open(OUT, "w"), indent=1)
            P, truth = MD.plant("fresh:lat", "one-to-one", 5); P = shuffle(P, q); fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
            ts = [t for t, _ in fc.most_common()]; perm = {}; r = random.Random(11)
            for i in range(0, len(ts), 5):
                g = ts[i:i + 5]; v = [truth[t] for t in g]; r.shuffle(v); perm.update(zip(g, v))
            out["N2 Latin permuted-truth q=0.75"] = run(S, "N2 perm", P, perm, lm, pmi, rng); json.dump(out, open(OUT, "w"), indent=1)
    summ = {}
    for arm in ("q=0.75", "q=0.0"):
        for k in KS:
            for sc in ("LL", "ctx", "coocc"):
                fr = [x for key, v in out.items() if key.startswith("fresh") and key.endswith(arm) for x in (v[k][sc] or [])]
                if fr: summ[f"{arm} k={k} {sc}"] = summarise(fr)
    for key in ("N1 Dstream q=0.75", "N2 Latin permuted-truth q=0.75"):
        for k in KS:
            for sc in ("LL", "ctx", "coocc"):
                if out[key][k][sc]: summ[f"{key} k={k} {sc}"] = summarise(out[key][k][sc])
    out["summary"] = summ; json.dump(out, open(OUT, "w"), indent=1)
    for k_, v in summ.items(): print(k_, v)


# ---------------- v2 (registered 2026-12-11): deranged controls on all plants, in-text decoys, ctx baseline keyed by word ----------------
def run2(S, name, P, truth, lm, pmi, test, decoy):
    fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l); types = [t for t, c in fc.most_common() if c >= 3]; rank = {t: i for i, t in enumerate(types)}
    BL = [fit[i:i + NE.BLOCK] for i in range(0, len(fit) - NE.BLOCK + 1, NE.BLOCK)]; inb = collections.defaultdict(list)
    for j, b in enumerate(BL):
        for t in {t for l in b for t in l}: inb[t].append(j)
    res = {}; LL0 = {}
    for k in KS:
        seed = {t: truth[t] for t in types[:k]}; sw = set(seed.values()); items = []; index = []; cands = {}
        for t in test:
            if decoy == "lm":
                r0 = lm.ix[truth[t]]; near = sorted((x for x in range(len(lm.words)) if x != r0 and lm.words[x] not in sw), key=lambda x: abs(x - r0))[:ND]; dec = [lm.words[x] for x in near]
            else:
                others = [u for u in types[k:] if u != t and truth[u] != truth[t] and truth[u] not in sw]; others.sort(key=lambda u: abs(rank[u] - rank[t])); dec = [truth[u] for u in others[:ND]]
            cands[t] = [truth[t]] + dec
            bl = inb[t]; bl = [bl[i] for i in np.linspace(0, len(bl) - 1, min(NBLK, len(bl))).astype(int)]
            for w in cands[t]:
                key = dict(seed); key[t] = w
                for j in bl:
                    txt, spans, _ = NE.render(BL[j], key, MODE)[0]; items.append((txt, spans)); index.append((t, w))
        t0 = time.time(); lps = C.batch_lps(S, items); ll = collections.defaultdict(float)
        for (t, w), v in zip(index, lps): ll[(t, w)] += v
        if k == 0: LL0 = dict(ll)
        co = {}
        for t in test:
            occ = [l for l in fit if t in l]
            for w in cands[t]: co[(t, w)] = sum(pmi(w, seed[s_]) for l in occ for s_ in l if s_ in seed and s_ != t)
        def frac(score):
            out, top = [], []
            for t in test:
                v = [score[(t, w)] for w in cands[t]]; out.append((sum(x > v[0] for x in v[1:]) + 0.5 * sum(x == v[0] for x in v[1:])) / (len(v) - 1))
            return out
        ctx = None
        if k:
            need = [(t, w) for t in test for w in cands[t] if (t, w) not in LL0]
            if need:   # candidates new at this k (decoy lists shift as seeds are excluded): score their k = 0 baseline
                it2, ix2 = [], []
                for t, w in need:
                    bl = inb[t]; bl = [bl[i] for i in np.linspace(0, len(bl) - 1, min(NBLK, len(bl))).astype(int)]
                    for j in bl: txt, spans, _ = NE.render(BL[j], {t: w}, MODE)[0]; it2.append((txt, spans)); ix2.append((t, w))
                for kk, v in zip(ix2, C.batch_lps(S, it2)): LL0[kk] = LL0.get(kk, 0.0) + v
            ctx = frac({kk: ll[kk] - LL0[kk] for kk in ll})
        res[k] = dict(LL=frac(ll), coocc=frac(co), ctx=ctx, n_cands=float(np.mean([len(c) for c in cands.values()])), minutes=round((time.time() - t0) / 60, 1))
        print(name, k, {s_: round(float(np.mean(v)), 3) for s_, v in res[k].items() if isinstance(v, list)}, res[k]["minutes"], flush=True)
    return res

def derange(truth, P, seed=11):
    fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l); ts = [t for t, _ in fc.most_common()]; out = dict(truth); r = random.Random(seed)
    for i in range(0, len(ts), 5):
        g = ts[i:i + 5]
        if len(g) < 2: continue
        v = [truth[t] for t in g]
        while True:
            pv = v[:]; r.shuffle(pv)
            if all(a != b for a, b in zip(v, pv)): break
        out.update(zip(g, pv))
    return out

def main2():
    S = NE.Scorer(); out = {}; OUT = R / "reports/sparse_key_v2.json"; lms = {}
    def getlm(spec):
        if spec not in lms: lm = MD.LM(MD.lm_tokens(spec)); lms[spec] = (lm, PMI(MD.lm_tokens(spec), lm.words))
        return lms[spec]
    for spec, ls in PLANTS:
        P0, truth = MD.plant(spec, "one-to-one", 5); P = shuffle(P0, 0.75); lm, pmi = getlm(ls); der = derange(truth, P)
        fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l); types = [t for t, c in fc.most_common() if c >= 3]
        elig = [t for t in types[100:] if truth[t] in lm.ix and der[t] in lm.ix]; test = [elig[i] for i in np.linspace(0, len(elig) - 1, min(60, len(elig))).astype(int)]
        for arm, tr, dec in (("A", truth, "lm"), ("B", der, "lm"), ("C", truth, "text"), ("D", der, "text")):
            out[f"{spec} {arm}"] = run2(S, f"{spec} {arm}", P, tr, lm, pmi, test, dec); json.dump(out, open(OUT, "w"), indent=1)
    lm, pmi = getlm("Latin"); P = shuffle(MD.nulls_text("Dstream"), 0.75); fit, _ = MD.split(P); fc = collections.Counter(w for l in fit for w in l)
    pt = {t: lm.words[min(i, len(lm.words) - 1)] for i, (t, _) in enumerate(fc.most_common())}; types = [t for t, c in fc.most_common() if c >= 3]
    el = [t for t in types[100:] if pt[t] in lm.ix]; test = [el[i] for i in np.linspace(0, len(el) - 1, min(60, len(el))).astype(int)]
    out["N1 Dstream"] = run2(S, "N1 Dstream", P, pt, lm, pmi, test, "lm"); json.dump(out, open(OUT, "w"), indent=1)
    def boot(x, B=2000):
        x = np.array(x); idx = np.random.default_rng(0).integers(0, len(x), (B, len(x))); m = x[idx].mean(1); return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]
    def bdiff(a, b, B=2000):
        a, b = np.array(a), np.array(b); g = np.random.default_rng(1); ma = a[g.integers(0, len(a), (B, len(a)))].mean(1); mb = b[g.integers(0, len(b), (B, len(b)))].mean(1); d = mb - ma
        return round(float(b.mean() - a.mean()), 3), [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]
    summ = {}
    for k in KS:
        for sc in ("LL", "ctx", "coocc"):
            if k == 0 and sc == "ctx": continue
            for arm in "ABCD":
                fr = [x for key, v in out.items() if key.endswith(" " + arm) for x in v[k][sc]]
                summ[f"k={k} {sc} {arm}"] = dict(mean=round(float(np.mean(fr)), 3), ci=boot(fr), top1=round(float(np.mean(np.array(fr) == 0)), 3), n=len(fr))
            for t_, c_ in (("A", "B"), ("C", "D")):
                summ[f"k={k} {sc} {c_}-{t_}"] = bdiff([x for key, v in out.items() if key.endswith(" " + t_) for x in v[k][sc]], [x for key, v in out.items() if key.endswith(" " + c_) for x in v[k][sc]])
                for spec, _ in PLANTS: summ[f"k={k} {sc} {c_}-{t_} {spec}"] = bdiff(out[f"{spec} {t_}"][k][sc], out[f"{spec} {c_}"][k][sc])
            if out["N1 Dstream"][k][sc]: summ[f"k={k} {sc} N1"] = dict(mean=round(float(np.mean(out["N1 Dstream"][k][sc])), 3), ci=boot(out["N1 Dstream"][k][sc]))
    rel = []
    for k in (0, 10, 30):
        for sc in ("LL", "ctx", "coocc"):
            c = summ.get(f"k={k} {sc} C"); d = summ.get(f"k={k} {sc} D-C")
            if c and d and c["top1"] >= 0.065 and c["mean"] <= 0.40 and c["ci"][1] < 0.5 and d[0] >= 0.05 and d[1][0] > 0: rel.append((k, sc))
    out["summary"] = summ; out["ga_release"] = rel; json.dump(out, open(OUT, "w"), indent=1)
    for k_, v in summ.items():
        if " fresh" not in k_: print(k_, v)
    print("GA RELEASE", rel)

if __name__ == "__main__" and os.environ.get("SK_V2"): main2()
