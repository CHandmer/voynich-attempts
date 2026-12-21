"""Registered 2026-12-10 (NOTES, "MCMC word dictionary, plain rung"). Casey: guess a word-to-word translation and iterate.
f: cipher word type (>= 2 fit-half tokens) -> one of the LM's top-2000 words (many-to-one allowed). Objective: within-line
bigram log-likelihood of the decoded fit half under an interpolated-KN word-bigram LM. Search: heat-bath Gibbs over each
type's full candidate list, annealed. 4 chains: frequency-rank "lucky guess" (started cold) + 3 random starts (annealed hot->cold).
"Makes sense" = held-out word-order gain G (bits/pair, within-line shuffle minus in order), scored pairs only.
  --controls : 12 plants + 10 null runs -> reports/mcmc_dict_controls.json (tau, gate)
  --vms      : only if the gate passed -> reports/mcmc_dict.json"""
import sys, os, re, json, math, zlib, random, collections, pathlib, time
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import repeat_by_word as RB, plural_doubling as PD, alpha_numerals as AN
R = RB.R; CORP = R / "data/corpora"
MINC = int(os.environ.get("MCMC_MINC", 25)); SWAPS = int(os.environ.get("MCMC_SWAPS", 20)); V = 2000; SWEEPS = int(os.environ.get("MCMC_SWEEPS", 300)); NSHUF = 20

# ---------------- corpora (2026-12-10 amendment: gate windows disjoint from dev windows and from the LM) ----------------
def toks_file(p): return PD.words_of(open(p, encoding="utf-8", errors="replace").read())
def gut(p):
    t = open(p, encoding="utf-8", errors="replace").read(); a = t.find("*** START"); b = t.find("*** END")
    return PD.words_of(t[t.find("\n", a) if a >= 0 else 0: b if b > 0 else None])
GMH = lambda: toks_file(CORP / "medieval/gmh.txt")
def lm_tokens(spec):
    if spec == "Latin": return PD.words_of(AN.bible("Latin")) + toks_file(CORP / "pliny_norm.txt")
    if spec == "Italian": return PD.words_of(AN.bible("Italian"))
    if spec == "German": return GMH()[:60000]                       # Parzival, first 60k words
    if spec == "Latin-sameBible": return PD.words_of(AN.bible("Latin"))[:-35000] + toks_file(CORP / "pliny_norm.txt")
    if spec == "Italian-sameBible": return PD.words_of(AN.bible("Italian"))[:-35000]
    if spec == "French": return PD.words_of(AN.bible("French"))
    if spec == "English": return PD.words_of(AN.bible("English"))
    if spec == "Latin-medgenre": return toks_file(CORP / "genre/lat_celsus5.txt") + toks_file(CORP / "genre/lat_apicius.txt")
def plant_tokens(spec, seed):
    if spec == "dev:Latin": return toks_file(CORP / "medieval/lat_med_herbal.txt")
    if spec == "dev:Italian": return gut(CORP / "pg1012.txt")[:35000]
    if spec == "dev:German": return GMH()[-35000:]
    if spec == "dev:Latin-bible": return PD.words_of(AN.bible("Latin"))[-35000:]
    if spec == "dev:Italian-bible": return PD.words_of(AN.bible("Italian"))[-35000:]
    if spec == "gate:Latin": return gut(CORP / "pg23306.txt")      # Descartes, Meditationes (~24k words; both seeds same text)
    if spec == "gate:Italian": return gut(CORP / "pg1012.txt")[35000:68000] if seed == 3 else gut(CORP / "pg1012.txt")[68000:101000]
    if spec == "gate:German": return GMH()[60000:95000]
    if spec == "fresh:ita": return toks_file(CORP / "genre/ita_cucina.txt")
    if spec == "fresh:frm": return toks_file(CORP / "genre/frm_menagier.txt")
    if spec == "fresh:enm": return toks_file(CORP / "genre/enm_henslow.txt") + toks_file(CORP / "genre/enm_cury.txt")
    if spec == "fresh:lat": return toks_file(CORP / "genre/lat_apicius.txt")              # both seeds same window (count the gate by text)

class LM:
    def __init__(self, toks, D=0.75):
        cnt = collections.Counter(toks); self.words = [w for w, _ in cnt.most_common(V)]; ix = {w: i for i, w in enumerate(self.words)}
        ids = np.array([ix.get(w, V) for w in toks]); M = np.zeros((V + 1, V + 1)); np.add.at(M, (ids[:-1], ids[1:]), 1)
        ca = M.sum(1, keepdims=True); n1a = (M > 0).sum(1, keepdims=True); pc = (M > 0).sum(0); pc = pc / pc.sum()
        P = np.maximum(M - D, 0) / np.maximum(ca, 1) + D * n1a / np.maximum(ca, 1) * pc[None, :]
        P = P[:V, :V]; P /= P.sum(1, keepdims=True); self.L = np.log2(P).astype(np.float64); self.diag = np.diag(self.L).copy()
        self.uni = np.array([cnt[w] for w in self.words], float); self.uni /= self.uni.sum(); self.ix = ix

# ---------------- cipher texts ----------------
def split(pages):   # pages: dict key -> list of lines (lists of tokens)
    fit = [l for k, ls in pages.items() if zlib.crc32(k.encode()) % 2 == 0 for l in ls]
    held = [l for k, ls in pages.items() if zlib.crc32(k.encode()) % 2 == 1 for l in ls]
    return fit, held

def solve(pages, lm, seed=0, truth=None, mode='default', keep_keys=False):
    fit, held = split(pages)
    fc = collections.Counter(w for l in fit for w in l); types = [w for w, c in fc.most_common() if c >= MINC]; ti = {w: i for i, w in enumerate(types)}; n = len(types)
    pc = collections.Counter((ti[a], ti[b]) for l in fit for a, b in zip(l, l[1:]) if a in ti and b in ti)
    pa = np.array([a for a, b in pc]); pb = np.array([b for a, b in pc]); pw = np.array(list(pc.values()), float)
    right = [[] for _ in range(n)]; left = [[] for _ in range(n)]; selfc = np.zeros(n)
    for (a, b), c in pc.items():
        if a == b: selfc[a] += c
        else: right[a].append((b, c)); left[b].append((a, c))
    right = [(np.array([u for u, _ in r], int), np.array([c for _, c in r], float)) for r in right]
    left = [(np.array([u for u, _ in r], int), np.array([c for _, c in r], float)) for r in left]
    # unscored token positions (line-first, or left neighbour unmapped) take the LM unigram
    ucount = np.zeros(n)
    for l in fit:
        for j, w in enumerate(l):
            if w in ti and not (j > 0 and l[j - 1] in ti): ucount[ti[w]] += 1
    nt = np.array([fc[t] for t in types], float); lu = np.log2(lm.uni); g = lambda x: np.where(x > 0, x * np.log2(np.maximum(x, 1e-300)), 0.0)
    # deviation 2026-12-10 (smoke test, before controls): full cipher likelihood = LM(f(c)) + channel term sum_t n_t log(n_t / N_f(t)),
    # the MLE many-to-one channel; without it the search collapses onto a few frequent words.
    L = lm.L
    def obj(f):
        N = np.bincount(f, weights=nt, minlength=V)
        return float(np.sum(pw * L[f[pa], f[pb]]) + ucount @ lu[f] + np.sum(g(nt)) - np.sum(g(N)))
    def chain(f, T0, T1, rng):
        best = (obj(f), f.copy()); Ts = np.geomspace(T0, T1, SWEEPS)
        for T in Ts:
            N = np.bincount(f, weights=nt, minlength=V)
            for t in rng.permutation(n):
                N[f[t]] -= nt[t]
                s = selfc[t] * lm.diag + ucount[t] * lu - (g(N + nt[t]) - g(N))
                u, c = right[t]
                if len(u): s = s + L[:, f[u]] @ c
                u, c = left[t]
                if len(u): s = s + c @ L[f[u], :]
                p = np.exp((s - s.max()) / T); p /= p.sum(); f[t] = min(np.searchsorted(np.cumsum(p), rng.random()), V - 1); N[f[t]] += nt[t]
            o = obj(f)
            if SWAPS:   # deviation 2026-12-10 (dev seed 0): swap moves between two types' words, Metropolis at T
                for _ in range(SWAPS * n):
                    a, b = rng.integers(0, n, 2)
                    if f[a] == f[b]: continue
                    f[a], f[b] = f[b], f[a]; o2 = obj(f)
                    if o2 >= o or rng.random() < 2 ** ((o2 - o) / T): o = o2
                    else: f[a], f[b] = f[b], f[a]
            if o > best[0]: best = (o, f.copy())
        return best
    rng = np.random.default_rng(seed); chains = []; starts = {}
    f0 = np.minimum(np.arange(n), V - 1); frank = f0.copy()
    if mode == "truthstart":   # amendment 2026-12-10 (Casey): is descent orderly from a good start? cold chains from truth / half-truth / rank
        ftrue = np.array([lm.ix.get(truth[t], -1) for t in types]); oov = ftrue < 0; ftrue[oov] = rng.choice(V, int(oov.sum()), p=lm.uni)
        for name, frac in (("truth", 1.0), ("half-truth A", 0.5), ("half-truth B", 0.5), ("rank-match", None)):
            if frac is None: g0 = frank.copy()
            else:
                g0 = ftrue.copy(); m = rng.random(n) >= frac; g0[m] = rng.choice(V, int(m.sum()), p=lm.uni)
            starts[name] = g0.copy(); chains.append((name + " (cold)",) + chain(g0, 0.5, 0.1, rng))
    else:
        chains.append(("rank-match (cold)",) + chain(f0.copy(), 0.5, 0.1, rng))
        for k in range(3):
            f0 = rng.choice(V, n, p=lm.uni); chains.append((f"random {k} (annealed)",) + chain(f0, 3.0, 0.1, rng))
    bi = max(range(len(chains)), key=lambda i: chains[i][1]); f = chains[bi][2]
    # agreement: token-weighted share of fit tokens (mapped types) where all 4 chains agree
    w = np.array([fc[t] for t in types], float); agree = float(np.sum(w * np.all([c[2] == chains[0][2] for c in chains], 0)) / w.sum())
    # held-out
    dec = {t: lm.words[f[i]] for t, i in ti.items()}; fi = {t: f[i] for t, i in ti.items()}
    def pair_bits(lines):
        s = 0.0; m = 0
        for l in lines:
            for a, b in zip(l, l[1:]):
                if a in fi and b in fi: s -= L[fi[a], fi[b]]; m += 1
        return s, m
    so, mo = pair_bits(held); r2 = random.Random(seed + 99); ss = sm = 0
    for _ in range(NSHUF):
        a, b = pair_bits([r2.sample(l, len(l)) for l in held]); ss += a; sm += b
    ntok = sum(len(l) for l in held); cov = sum(w_ in fi for l in held for w_ in l) / ntok
    out = dict(types_mapped=n, fit_tokens=sum(len(l) for l in fit), held_tokens=ntok, held_coverage=round(cov, 4), held_pairs_scored=mo,
               bits_in_order=round(so / mo, 4), bits_shuffled=round(ss / sm, 4), G=round(ss / sm - so / mo, 4), chain_agreement=round(agree, 4),
               chains=[(c[0], round(c[1], 1)) for c in chains], best_chain=chains[bi][0], distinct_words_used=int(len(set(f.tolist()))))
    if truth is not None:
        ft = np.array([lm.ix.get(truth[t], f[i]) for i, t in enumerate(types)]); out["objective_truth_key"] = round(obj(ft), 1)
        # diagnostic (advisor 12-10): held pairs where both true words are in vocab: in-order bits under truth key vs found key
        hb = [0.0, 0.0, 0]
        for l in held:
            for a, b in zip(l, l[1:]):
                if a in ti and b in ti and truth[a] in lm.ix and truth[b] in lm.ix:
                    hb[0] -= L[lm.ix[truth[a]], lm.ix[truth[b]]]; hb[1] -= L[fi[a], fi[b]]; hb[2] += 1
        out["held_invocab_pairs"] = dict(n=hb[2], bits_truth_key=round(hb[0] / max(1, hb[2]), 3), bits_found_key=round(hb[1] / max(1, hb[2]), 3))
        band = {}
        for lo, hi in ((2, 2), (3, 5), (6, 20), (21, 10 ** 9)):
            r = [dec[t] == truth[t] for l in fit for t in l if t in dec and lo <= fc[t] <= hi]
            band[f"{lo}-{hi if hi < 10**9 else 'up'}"] = (len(r), round(sum(r) / max(1, len(r)), 3))
        out["fit_accuracy_by_type_count"] = band
        acc = lambda lines: (lambda r: round(sum(r) / max(1, len(r)), 4))([dec[t] == truth[t] for l in lines for t in l if t in dec])
        dr = {t: lm.words[frank[i]] for t, i in ti.items()}
        rr = [dr[t] == truth[t] for l in held for t in l if t in dr]; out["held_accuracy_rank_start"] = round(sum(rr) / max(1, len(rr)), 4)
        out.update(held_accuracy=acc(held), fit_accuracy=acc(fit),
                   held_truth_in_vocab=round(np.mean([truth[t] in lm.ix for l in held for t in l if t in dec]), 4))
    if truth is not None and mode == "truthstart":
        def accf(g):
            d = {t: lm.words[g[i]] for t, i in ti.items()}; r = [d[t] == truth[t] for l in held for t in l if t in d]; return round(sum(r) / max(1, len(r)), 4)
        out["start_vs_end"] = {c[0]: dict(start_acc=accf(starts[c[0].replace(" (cold)", "")]), start_obj=round(obj(starts[c[0].replace(" (cold)", "")]), 1),
                                          end_acc=accf(c[2]), end_obj=round(c[1], 1)) for c in chains}
    if keep_keys:
        out["keys"] = {c[0]: {t: lm.words[c[2][i]] for t, i in ti.items()} for c in chains}
        if truth is not None: out["truth"] = {t: truth[t] for t in types}
        out["held_lines"] = held
    return out

def vms_pages(path): return {k: ls for k, ls in RB.load(R / path).items()}
def shape(): LL, LP = PD.vms_dist(); return LL, LP
def plant(spec, key, seed):
    toks = plant_tokens(spec, seed); N = sum(len(l) for ls in vms_pages("data/raw/ZL3b-n.txt").values() for l in ls); toks = toks[:N]
    rng = random.Random(1000 * seed + len(key)); LL, LP = shape(); pages = PD.cut(toks, rng, LL, LP)
    vocab = sorted(set(toks)); rng.shuffle(vocab); code = {w: i for i, w in enumerate(vocab)}; truth = {}; P = {}
    for pi, p in enumerate(pages):
        out = []
        for l in p:
            ol = []
            for w in l:
                c = f"x{code[w]}" + (f"_{rng.randrange(2)}" if key == "homophone2" else ""); truth[c] = w; ol.append(c)
            out.append(ol)
        P[f"p{pi:04d}"] = out
    return P, truth

def nulls_text(name):
    if name == "VMS shuffled within lines":
        r = random.Random(9); return {k: [r.sample(l, len(l)) for l in ls] for k, ls in vms_pages("data/raw/ZL3b-n.txt").items()}
    if name == "Timm":
        import info_ledger as IL; return {k: [ws for ws, _, _ in ls] for k, _, ls in IL.get("gen:Timm")}
    if name == "Dstream":
        import census as C, dstream as DS
        C.set_text_class("VMS"); P = vms_pages("data/raw/ZL3b-n.txt"); lam = json.load(open(R / "reports/dstream.json"))["model"]["lam"]
        ch = DS.Chain([l for ls in P.values() for l in ls], 3, C.glyphs); rng = random.Random(1)
        return {k: [DS.gen_line(ch, len(l), lam, rng) for l in ls] for k, ls in P.items()}

def job(a):
    kind, lm_spec, text, seed = a; t0 = time.time(); lm = LM(lm_tokens(lm_spec))
    if kind == "plant": P, truth = plant(text[0], text[1], seed)
    elif kind == "null": P, truth = nulls_text(text), None
    else: P, truth = vms_pages(text), None
    r = solve(P, lm, seed=seed, truth=truth, mode=os.environ.get('MCMC_MODE', 'default'), keep_keys=bool(os.environ.get('MCMC_KEYS'))); r.update(kind=kind, lm=lm_spec, text=text, seed=seed, minutes=round((time.time() - t0) / 60, 1))
    print(json.dumps(r), flush=True); return r

SETTINGS = lambda: dict(min_type_count=MINC, swaps_per_type_per_sweep=SWAPS, sweeps=SWEEPS, vocab=V, shuffles=NSHUF, success="held acc >= 0.30 and chain agreement >= 0.5",
                        vms_rule="agreement > every null's and >= 0.5 in both transcriptions (G reported only)")
LANGS = ("Latin", "Italian", "German")
if __name__ == "__main__":
    import multiprocessing as mp
    if "--dev" in sys.argv:   # dev checks (advisor 12-10): German homophone (gate LM), same-Bible splits, medical-genre Latin LM
        J = [("plant", "German", ("dev:German", "one-to-one"), 0), ("plant", "German", ("dev:German", "homophone2"), 0),
             ("plant", "Latin-sameBible", ("dev:Latin-bible", "one-to-one"), 0), ("plant", "Italian-sameBible", ("dev:Italian-bible", "one-to-one"), 0),
             ("plant", "Latin-medgenre", ("dev:Latin", "one-to-one"), 0)]
        with mp.Pool(2) as pool: res = pool.map(job, J, chunksize=1)
        json.dump(dict(settings=SETTINGS(), runs=res), open(R / "reports/mcmc_dict_dev.json", "w"), indent=1, default=float)
    if "--truthstart" in sys.argv:   # amendment 2026-12-10: cross-text dev plants (+ German same-work reference); keys saved for the recognition check
        os.environ["MCMC_MODE"] = "truthstart"; os.environ["MCMC_KEYS"] = "1"
        J = [("plant", "Italian", ("dev:Italian", "one-to-one"), 0), ("plant", "Latin", ("dev:Latin", "one-to-one"), 0),
             ("plant", "Latin", ("gate:Latin", "one-to-one"), 3), ("plant", "German", ("dev:German", "one-to-one"), 0)]
        with mp.Pool(2) as pool: res = pool.map(job, J, chunksize=1)
        json.dump(dict(settings=SETTINGS(), runs=res), open(R / "data/mcmc_truthstart_keys.json", "w"), default=float)
        slim = [{k: v for k, v in r.items() if k not in ("keys", "truth", "held_lines")} for r in res]
        json.dump(dict(settings=SETTINGS(), runs=slim), open(R / "reports/mcmc_truthstart.json", "w"), indent=1, default=float)
        for r in slim: print(r["text"], r["lm"], r["start_vs_end"])
    if "--controls" in sys.argv:
        J = [("plant", L_, (f"gate:{L_}", k), s_) for L_ in LANGS for k in ("one-to-one", "homophone2") for s_ in (3, 4)]
        J += [("null", L_, nm, 1) for nm in ("VMS shuffled within lines", "Timm", "Dstream") for L_ in LANGS]
        J += [("plant", "Italian", ("gate:Latin", "one-to-one"), 3)]   # wrong-language null
        with mp.Pool(2) as pool: res = pool.map(job, J, chunksize=1)
        res[-1]["kind"] = "null-wronglang"
        nulls = [r for r in res if r["kind"].startswith("null")]; plants = [r for r in res if r["kind"] == "plant"]
        for r in plants: r["success"] = bool(r["held_accuracy"] >= 0.30 and r["chain_agreement"] >= 0.5)
        ok = sum(r["success"] for r in plants)
        out = dict(settings=SETTINGS(), tau_G=max(r["G"] for r in nulls), max_null_agreement=max(r["chain_agreement"] for r in nulls),
                   plants_succeeded=ok, gate_passed=ok >= 8, runs=res)
        json.dump(out, open(R / "reports/mcmc_dict_controls.json", "w"), indent=1, default=float)
        print("plants succeeded", ok, "/ 12 gate", ok >= 8, "max null agreement", out["max_null_agreement"])
    if "--vms" in sys.argv:
        C_ = json.load(open(R / "reports/mcmc_dict_controls.json")); assert C_["gate_passed"], "gate failed: no VMS run"
        J = [("vms", L_, p, 1) for p in ("data/raw/ZL3b-n.txt", "data/raw/IT2a-n.txt") for L_ in LANGS]
        with mp.Pool(2) as pool: res = pool.map(job, J, chunksize=1)
        bar = max(0.5, C_["max_null_agreement"]); verdict = {}
        for L_ in LANGS:
            rs = [r for r in res if r["lm"] == L_]
            verdict[L_] = "candidate reading" if all(r["chain_agreement"] > bar for r in rs) else "no reading"
        json.dump(dict(settings=SETTINGS(), agreement_bar=bar, verdict=verdict, runs=res), open(R / "reports/mcmc_dict.json", "w"), indent=1, default=float)
        print(verdict)
