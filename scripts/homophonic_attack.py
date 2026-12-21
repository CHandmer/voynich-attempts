"""Pre-registered (NOTES 2026-11-23): homophonic letter-cipher solve of VMS word-feature streams; planted controls, shuffle and Markov nulls.
-> data/out_homophonic_attack.json"""
import sys, json, math, random, pathlib, collections, unicodedata
import numpy as np
from numba import njit
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
L = 26
# ---------------------------------------------------------------- language models
def letters(words):
    s = unicodedata.normalize("NFD", "".join(words).lower()); return np.array([ord(c) - 97 for c in s if "a" <= c <= "z"], dtype=np.int32)
ORD = 5
def lm4(x, order=ORD):
    C = [np.zeros((L,) * (n + 1), dtype=np.float32) for n in range(order)]
    for n in range(order):
        idx = tuple(x[i: len(x) - n + i] for i in range(n + 1)); np.add.at(C[n], idx, 1)
    P = (C[0] + 1) / (C[0].sum() + L); uni = P.copy()
    for n in range(1, order):
        c = C[n]; tot = c.sum(-1, keepdims=True); T = (c > 0).sum(-1, keepdims=True); lam = np.where(tot > 0, tot / (tot + T), 0.0)
        with np.errstate(invalid="ignore", divide="ignore"): P = lam * np.where(tot > 0, c / np.maximum(tot, 1), 0) + (1 - lam) * P[None]
    return np.log2(P).astype(np.float32), np.log2(uni).astype(np.float64)
@njit(cache=True)
def score_all(plain, lp):
    s = 0.0
    for i in range(4, plain.shape[0]):
        a, b, c, d, e = plain[i - 4], plain[i - 3], plain[i - 2], plain[i - 1], plain[i]
        if a >= 0 and b >= 0 and c >= 0 and d >= 0 and e >= 0: s += lp[a, b, c, d, e]
    return s
@njit(cache=True)
def kl(cnt, N, lu):
    s = 0.0
    for l in range(cnt.shape[0]):
        if cnt[l] > 0: q = cnt[l] / N; s += q * (math.log2(q) - lu[l])
    return s
@njit(cache=True)
def anneal(stream, M, lp, lu, w, ptr, idx, iters, T0, T1, seed, mp):
    np.random.seed(seed); N = stream.shape[0]; plain = np.empty(N, np.int32); cnt = np.zeros(lu.shape[0])
    for i in range(N): plain[i] = mp[stream[i]]; cnt[plain[i]] += 1
    cur = score_all(plain, lp) - w * N * kl(cnt, N, lu); best = cur; bestmp = mp.copy(); stamp = np.zeros(N, np.int32); ends = np.empty(N, np.int32); st = 0
    for it in range(iters):
        T = T0 * (T1 / T0) ** (it / iters); s = np.random.randint(M); ns = ptr[s + 1] - ptr[s]
        if ns == 0: continue
        nl = np.random.randint(lu.shape[0])
        if nl == mp[s]: continue
        st += 1; ne = 0
        for q in range(ptr[s], ptr[s + 1]):
            j = idx[q]
            for e in range(j, min(j + 5, N)):
                if e >= 4 and stamp[e] != st: stamp[e] = st; ends[ne] = e; ne += 1
        old = 0.0
        for k in range(ne):
            e = ends[k]; old += lp[plain[e - 4], plain[e - 3], plain[e - 2], plain[e - 1], plain[e]]
        ol = mp[s]; k0 = kl(cnt, N, lu)
        for q in range(ptr[s], ptr[s + 1]): plain[idx[q]] = nl
        cnt[ol] -= ns; cnt[nl] += ns; k1 = kl(cnt, N, lu)
        new = 0.0
        for k in range(ne):
            e = ends[k]; new += lp[plain[e - 4], plain[e - 3], plain[e - 2], plain[e - 1], plain[e]]
        dlt = new - old - w * N * (k1 - k0)
        if dlt >= 0 or np.random.random() < math.exp(dlt / (T * N)):
            mp[s] = nl; cur += dlt
            if cur > best: best = cur; bestmp[:] = mp
        else:
            for q in range(ptr[s], ptr[s + 1]): plain[idx[q]] = ol
            cnt[ol] += ns; cnt[nl] -= ns
    return bestmp, best
def solve(train, M, LMp, seed, iters, T0=0.02, T1=0.0002, restarts=2, w=3.0):
    lp, lu = LMp
    order = np.argsort(train, kind="stable"); cnt = np.bincount(train, minlength=M); ptr = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    best = None
    for r in range(restarts):
        rng = np.random.default_rng(seed * 10 + r); mp = rng.integers(0, L, M).astype(np.int32)
        m, s = anneal(train.astype(np.int32), M, lp, lu, w, ptr, order.astype(np.int64), iters, T0, T1, seed * 10 + r, mp)
        if best is None or s > best[1]: best = (m.copy(), s)
    return best[0]
def evaluate(test, mp, LMp, vocab):
    lp = LMp[0]; plain = mp[test]; n = len(plain) - 4; H = -score_all(plain.astype(np.int32), lp) / max(n, 1)
    s = "".join(chr(97 + c) for c in plain); i = cov = 0
    while i < len(s):
        for k in range(12, 3, -1):
            if s[i:i + k] in vocab: cov += k; i += k; break
        else: i += 1
    return float(H), cov / len(s), s
# ---------------------------------------------------------------- VMS streams
def vms_streams():
    from genre_wordorder import OWN
    import core_syllable as CS, vms_compressor as VC
    GAL = {"k": "k", "t": "t", "p": "p", "f": "f", "cth": "t", "ckh": "k", "cph": "p", "cfh": "f"}
    def f(w):
        u = VC.units(w); p, c, s = CS.dec(w); g = next((GAL[x] for x in u if x in GAL), "-"); b = "ped" if any(x in ("cth", "ckh", "cph", "cfh") for x in u) else next((x for x in u if x in ("ch", "sh")), "-")
        return dict(S1=[(g, b)], S2=[c], S3=[(p, s)], S5=[("P", p), ("G", g, b), ("X", s)], S6=u)
    keys = sorted(OWN); test = set(keys[::5]); feats = {k: [f(w) for l in OWN[k] for w in l] for k in keys}; out = {}
    for S in ("S1", "S2", "S3", "S5", "S6"):
        allsym = collections.Counter(x for k in keys for fe in feats[k] for x in fe[S]); top = [x for x, _ in allsym.most_common(79)]
        code = {x: i for i, x in enumerate(top)}; other = len(top) if len(allsym) > 79 else None; M = len(top) + (1 if other is not None else 0)
        enc = lambda k: [code.get(x, other) for fe in feats[k] for x in fe[S]]
        tr = np.array([c for k in keys if k not in test for c in enc(k)], np.int32); te = np.array([c for k in keys if k in test for c in enc(k)], np.int32)
        out[S] = (tr, te, M)
    return out
def markov(tr, te, M, seed):
    rng = np.random.default_rng(seed); full = np.concatenate([tr, te]); T = np.ones((M, M)) * 1e-3; np.add.at(T, (full[:-1], full[1:]), 1); T /= T.sum(1, keepdims=True); cum = T.cumsum(1)
    def gen(n):
        x = np.empty(n, np.int32); x[0] = rng.choice(full)
        u = rng.random(n)
        for i in range(1, n): x[i] = min(np.searchsorted(cum[x[i - 1]], u[i]), M - 1)
        return x
    return gen(len(tr)), gen(len(te))
def plant(x, M, N, seed):
    rng = np.random.default_rng(seed); x = x[:N]; fr = np.bincount(x, minlength=L).astype(float); fr /= fr.sum(); present = [l for l in np.argsort(-fr) if fr[l] > 0]
    if M < len(present):   # fewer symbols than letters: rarest letters share the last symbol (polyphony; exact recovery impossible for them)
        hom = [[] for _ in range(L)]
        for i, l in enumerate(present): hom[l] = [min(i, M - 1)]
    else:
        k = np.where(fr > 0, 1, 0)
        while k.sum() < M: k[np.argmax(np.where(fr > 0, fr / (k + 1e-9), -1))] += 1
        hom = []; c = 0
        for l in range(L): hom.append(list(range(c, c + k[l]))); c += k[l]
    s = np.array([rng.choice(hom[l]) for l in x], np.int32); n_tr = int(0.8 * len(s)); return s[:n_tr], s[n_tr:], x[:n_tr], x[n_tr:]
# ---------------------------------------------------------------- jobs
LANGS = {}
def lang_texts():
    """Letter models: whole Bible translation (all books) + the medieval text where we have one. Planted control text: Latin herbal (not in any model)."""
    import multilang_stats as M_, verse_lines as VL, ga_scheme as GS, bible_families as BF, xml.etree.ElementTree as ET
    def bible(lang):
        root = ET.parse(BF.RAW / f"{lang}.xml").getroot(); return [w for s in root.iter("seg") for w in BF.words(lang, (s.text or ""))]
    C = M_.corpora(10 ** 6); T = {}
    med = {"Italian": "Dante (it)", "German": "Wolfram (gmh)", "Czech": "Dalimil (ces_old)", "English": "Chaucer (enm)", "French": "Old French couplets (fro)", "Dutch": "Maerlant (dum)"}
    for lang in ("Latin", "Italian", "German", "Czech", "English", "French", "Dutch", "Spanish", "Portuguese", "Hungarian", "Polish"):
        w = bible(lang)
        if lang in med: w += [x for l in VL.lines_of(VL.SRC[med[lang]], 300000) for x in GS.clean(l)]
        T[lang] = w
    herbal = GS.clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"]); return T, herbal
ITERS = {"S1": 1_500_000, "S2": 1_500_000, "S3": 1_500_000, "S5": 1_000_000, "S6": 300_000}
def job(a):
    tag, S, lang, tr, te, M, seed, truth_te = a; lp = LM[lang]; mp = solve(tr, M, lp, seed, ITERS[S])
    H, cov, s = evaluate(te, mp, lp, VOC[lang]); acc = float(np.mean(mp[te] == truth_te)) if truth_te is not None else None
    return dict(tag=tag, stream=S, lang=lang, seed=seed, H=H, coverage=cov, acc=acc, sample=s[:300], n_train=int(len(tr)), M=int(M))
def init():
    global LM, VOC
    T, herbal = lang_texts(); LM = {k: lm4(letters(v)) for k, v in T.items()}
    VOC = {k: {w for w, _ in collections.Counter(unicodedata.normalize("NFD", w).encode("ascii", "ignore").decode() for w in v if len(w) >= 4).most_common(5000)} for k, v in T.items()}
if __name__ == "__main__":
    init(); T, herbal = lang_texts(); H_L = letters(herbal); ST = vms_streams(); jobs = []
    for S, (tr, te, M) in ST.items():
        N = len(tr) + len(te); ptr, pte, xtr, xte = plant(np.tile(H_L, 1 + N // len(H_L)), M, N, 7); jobs.append(("planted", S, "Latin", ptr, pte, M, 1, xte))
        for lang in LM:
            jobs.append(("vms", S, lang, tr, te, M, 1, None))
            rng = np.random.default_rng(3)
            for s in range(2): jobs.append(("shuffle", S, lang, rng.permutation(tr), rng.permutation(te), M, 2 + s, None))
            for s in range(2): mtr, mte = markov(tr, te, M, 50 + s); jobs.append(("markov", S, lang, mtr, mte, M, 4 + s, None))
    print("streams:", {S: (len(tr), len(te), M) for S, (tr, te, M) in ST.items()}, "jobs", len(jobs), flush=True)
    with ProcessPoolExecutor(8, initializer=init) as ex: res = list(ex.map(job, jobs))
    OUT = {"runs": res, "valid": {}, "lead": []}
    for S in ST:
        P = [r for r in res if r["stream"] == S]; pl = next(r for r in P if r["tag"] == "planted"); nulls = [r for r in P if r["tag"] in ("shuffle", "markov")]
        nl_lat = [r["H"] for r in nulls if r["lang"] == "Latin"]; valid = pl["acc"] >= 0.8 and pl["H"] < min(nl_lat); OUT["valid"][S] = valid
        cen = []
        for lang in LM: nh = [r["H"] for r in nulls if r["lang"] == lang]; cen += [h - np.mean(nh) for h in nh]
        sd = float(np.std(cen)) or 1e-9
        print(f"\n== {S} (M {pl['M']}, train {pl['n_train']} symbols) planted Latin: acc {pl['acc']:.2f} H {pl['H']:.3f} vs Latin nulls min {min(nl_lat):.3f} -> {'VALID' if valid else 'VOID'}; null SD {sd:.3f}")
        print(f"   planted sample: {pl['sample'][:90]}")
        for lang in LM:
            v = next(r for r in P if r["tag"] == "vms" and r["lang"] == lang); nh = [r["H"] for r in nulls if r["lang"] == lang]; nc = [r["coverage"] for r in nulls if r["lang"] == lang]
            z = (np.mean(nh) - v["H"]) / sd; lead = valid and v["H"] < min(nh) and z >= 4 and v["coverage"] > max(nc)
            if lead: OUT["lead"].append((S, lang))
            print(f"   {lang:9s} VMS H {v['H']:.3f} cov {v['coverage']:.3f} | nulls H {min(nh):.3f}-{max(nh):.3f} cov max {max(nc):.3f} | z {z:+.1f}{'  LEAD' if lead else ''}  | {v['sample'][:60]}")
    print("\nleads:", OUT["lead"]); json.dump(OUT, open(D / "out_homophonic_attack.json", "w"), indent=1, default=float)
