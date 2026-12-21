"""Pre-registered 2026-11-22 (NOTES): genetic search for an INVERTIBLE slot-cipher scheme that turns natural-language plaintext into
text with the VMS's 12 battery statistics. Forward only. usage: ga_scheme.py <run> [seed]
runs: latin, italian, gibberish (trigram-gibberish Latin), shuffled (word-shuffled Latin), planted (positive control). -> data/ga/<run>_<seed>.json"""
import sys, json, math, random, pathlib, time, unicodedata, re
from collections import Counter, defaultdict
from multiprocessing import Pool
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = [str(R / "scripts"), str(R)]
from vms.battery import battery, NAMES
T = 12000                                   # tokens per scored text (like-for-like with the VMS reference)
PRE = ["", "qo", "q", "o", "ch", "sh", "d", "y", "s", "l"]
SUF = ["", "aiiin", "aiin", "ain", "eedy", "edy", "dy", "eey", "ey", "y", "ol", "al", "or", "ar", "am", "an", "in", "s", "r", "l", "m", "o"]
CORE = ["k", "t", "p", "f", "ckh", "cth", "e", "ee", "o", "a", "ch", "sh", "d", "l", "r", "s", "i", "ii", "y", "eo", "od", "ol", "ai", "q", "cph",
        "ke", "te", "che", "she", "pe", "fe", "ckhe", "cthe", "eee", "oo", "do", "lo", "ro", "so", "ka", "ta"]   # >= 26 so the core CAN be one-to-one
LF = ["", "p", "t", "k", "f", "d", "s", "y", "o"]; LL = ["", "m", "g", "l", "r", "y", "s"]; PROB = [0, 0.3, 0.6, 1.0]
NULLS = ["s", "o", "y", "dy", "ol", "chy", "daiin", "or"]; NPROB = [0, 0.05, 0.1, 0.2]
GCLS = ["y", "n", "l", "r", "s", "o"]          # previous word's last glyph classes for the context switch (+ other)
LET = "abcdefghijklmnopqrstuvwxyz"; LI = {c: i for i, c in enumerate(LET)}; VOW = set("aeiouy")
MODES = ["word", "syl", "bi", "tri"]
# ---------------------------------------------------------------- data
own = json.load(open(D / "ocr/own_transcription.json"))
OWN = [p for p in ([[w for w in t.split() if "?" not in w] for _, t in own[sc] if [w for w in t.split() if "?" not in w]] for sc in sorted(own)) if p]
LINES = [len(l) for p in OWN for l in p]; PLINES = [len(p) for p in OWN]
def trunc_pages(pages, N):
    out, n = [], 0
    for p in pages:
        q = []
        for l in p:
            if n >= N: break
            l = l[:N - n]; q.append(l); n += len(l)
        if q: out.append(q)
        if n >= N: break
    return out
def reference():
    first = trunc_pages(OWN, T); allw = [l for p in OWN for l in p]
    ref = battery({i: p for i, p in enumerate(first)})
    last = trunc_pages(OWN[::-1], T); ref2 = battery({i: p for i, p in enumerate(last)})
    rng = random.Random(0); boots = []
    for _ in range(100):
        ks = [rng.randrange(len(OWN)) for _ in OWN]; boots.append(battery({j: p for j, p in enumerate(trunc_pages([OWN[k] for k in ks], T))}))
    tol = {n: max(2 * float(np.nanstd([b[n] for b in boots])), abs(ref[n] - ref2[n])) for n in NAMES}
    return ref, tol
def clean(ws):
    out = []
    for w in ws:
        w = unicodedata.normalize("NFKD", w.lower()); w = re.sub(r"[^a-z]", "", w).replace("j", "i").replace("v", "u")
        if w: out.append(w)
    return out
def plaintext(run):
    import multilang_stats as M
    C = M.corpora(10 ** 9)
    if run == "italian": w = clean(C["Italian (Dante)"])
    else: w = clean(C["Medieval Latin (herbal / natural-history register) (lat_med_herbal)"])
    cut = int(0.6 * len(w)); tr, ho = w[:cut], w[cut:]
    if run == "gibberish":
        import decipher
        tr = ["".join(x) for x in decipher.gibberish(tr, seed=1)]; ho = ["".join(x) for x in decipher.gibberish(ho, seed=2)]
    if run == "shuffled":
        r = random.Random(5); tr = tr[:]; ho = ho[:]; r.shuffle(tr); r.shuffle(ho)
    return tr, ho
def syllables(w):
    out, cur, seen_v = [], "", False
    for ch in w:
        if ch in VOW: cur += ch; seen_v = True
        else:
            if seen_v: out.append(cur); cur = ""; seen_v = False
            cur += ch
    if cur:
        if out and not seen_v: out[-1] += cur
        else: out.append(cur)
    return out
def chunks(w, mode):
    if mode == "word": return [w]
    if mode == "syl": return syllables(w)
    k = 2 if mode == "bi" else 3; return [w[i:i + k] for i in range(0, len(w), k)]
# ---------------------------------------------------------------- genome
def rand_genome(rng, freq_rank=None):
    g = {"mode": rng.randrange(4), "perm": rng.randrange(2), "ctx": [rng.random() < 0.3 for _ in GCLS],
         "lf": rng.randrange(len(LF)), "lfp": rng.randrange(4), "ll": rng.randrange(len(LL)), "llp": rng.randrange(4),
         "null": rng.randrange(len(NULLS)), "np": rng.randrange(4)}
    # "vaguely correct starting conditions": frequent letters -> frequent VMS components, with noise
    order = freq_rank or list(range(26))
    def table(n):
        t = [0] * 26
        for r, li in enumerate(order): t[li] = min(n - 1, max(0, int(r * n / 26 + rng.gauss(0, 2))))
        return t
    g["P"] = table(len(PRE)); g["P2"] = table(len(PRE)); g["S"] = table(len(SUF)); g["M"] = table(len(CORE))
    for k, n in (("Pa", len(PRE)), ("Sa", len(SUF)), ("Ma", len(CORE))): g[k] = [rng.randrange(n) if rng.random() < 0.2 else -1 for _ in range(26)]
    return g
SIZES = {"mode": 4, "perm": 2, "lf": len(LF), "lfp": 4, "ll": len(LL), "llp": 4, "null": len(NULLS), "np": 4}
TSIZE = {"P": len(PRE), "P2": len(PRE), "S": len(SUF), "M": len(CORE), "Pa": len(PRE), "Sa": len(SUF), "Ma": len(CORE)}
def mutate(g, rng, rate):
    h = json.loads(json.dumps(g))
    for k, n in SIZES.items():
        if rng.random() < rate * 4: h[k] = rng.randrange(n)
    for i in range(len(GCLS)):
        if rng.random() < rate * 2: h["ctx"][i] = not h["ctx"][i]
    for k, n in TSIZE.items():
        for i in range(26):
            if rng.random() < rate: h[k][i] = (rng.randrange(n) if not k.endswith("a") else (rng.randrange(n) if rng.random() < 0.5 else -1))
    return h
def cross(a, b, rng):
    h = {}
    for k in a:
        if isinstance(a[k], list): h[k] = [x if rng.random() < 0.5 else y for x, y in zip(a[k], b[k])]
        else: h[k] = a[k] if rng.random() < 0.5 else b[k]
    return h
# ---------------------------------------------------------------- encoder (returns pages and the plaintext chunk behind every token)
def pick(tab, alt, i, rng): return alt[i] if alt[i] >= 0 and rng.random() < 0.5 else tab[i]
def enc_chunk(c, g, rng, usep2):
    c = [x for x in c if x in LI]
    if not c: return ""
    if g["perm"] == 1: c = c[::-1]
    P = g["P2"] if usep2 else g["P"]
    if len(c) == 1: return CORE[pick(g["M"], g["Ma"], LI[c[0]], rng)]
    w = PRE[pick(P, g["Pa"], LI[c[0]], rng)] + "".join(CORE[pick(g["M"], g["Ma"], LI[x], rng)] for x in c[1:-1]) + SUF[pick(g["S"], g["Sa"], LI[c[-1]], rng)]
    return w or CORE[g["M"][LI[c[0]]]] + CORE[g["M"][LI[c[-1]]]]
def gcls(w):
    for i, x in enumerate(GCLS):
        if w.endswith(x): return i
    return len(GCLS)
def encode(words, g, seed, N=T):
    rng = random.Random(seed); stream = (c for w in words for c in chunks(w, MODES[g["mode"]]))
    pages, src, n = [], [], 0; prev = ""; done = False
    ctxset = set(i for i, b in enumerate(g["ctx"]) if b)
    for pl in (p for _ in range(100) for p in OWN):
        page = []
        for l in pl:
            line = []
            for i in range(len(l)):
                if n >= N: break
                if rng.random() < NPROB[g["np"]]: w, c = NULLS[g["null"]], None
                else:
                    c = next(stream, None)
                    if c is None: done = True; break
                    w = enc_chunk(c, g, rng, gcls(prev) in ctxset)
                    if not w: continue
                if i == 0 and rng.random() < PROB[g["lfp"]]: w = LF[g["lf"]] + w
                if i == len(l) - 1 and rng.random() < PROB[g["llp"]]: w = w + LL[g["ll"]]
                key = (w, i == 0, i == len(l) - 1, gcls(prev) in ctxset); line.append(w); src.append((key, c)); prev = w; n += 1
            if line: page.append(line)
            if n >= N or done: break
        if page: pages.append(page)
        if n >= N or done: break
    return pages, src, n
def decode_acc(g, train, held):
    """invertibility, measured by decoding: a decoder built from the key (encodings of the TRAIN plaintext, 3 seeds) decodes held-out text."""
    inv = defaultdict(Counter)
    for s in range(3):
        _, src, _ = encode(train, g, 100 + s, N=10 ** 9)
        for k, c in src: inv[k][c] += 1
    _, src, n = encode(held, g, 7, N=T)
    ok = sum(1 for k, c in src if inv.get(k) and inv[k].most_common(1)[0][0] == c)
    return ok / max(1, len(src))
# ---------------------------------------------------------------- fitness
def score(stats, ref, tol): return sum(min(abs(stats[n] - ref[n]) / tol[n], 5) for n in NAMES), sum(abs(stats[n] - ref[n]) <= tol[n] for n in NAMES)
def evaluate(args):
    g, seed = args
    pages, src, n = encode(TRAIN, g, seed)
    if n < T * 0.95: return 99.0, 0, 0.0
    acc = decode_acc_fast(g)
    if acc < 0.95: return 60 + (0.95 - acc) * 100, 0, acc
    f, k = score(battery({i: p for i, p in enumerate(pages)}), REF, TOL); return f, k, acc
def decode_acc_fast(g):
    """same decoder test, on the train plaintext's second half (cheap enough inside the search); the held-out version is the final check."""
    h = len(TRAIN) // 2; return decode_acc(g, TRAIN[:h], TRAIN[h:])
def valid_random(seed, tr, ho):
    """DEVIATION 2026-11-22 (NOTES): a random INVERTIBLE scheme for the positive control: a random genome hill-climbed on decode accuracy
    only (no battery statistic), until held-out decode accuracy >= 0.97."""
    r = random.Random(seed); g = rand_genome(r); a = decode_acc(g, tr, ho)
    for it in range(2000):
        h = mutate(g, r, 0.03); b = decode_acc(h, tr, ho)
        if b >= a: g, a = h, b
        if a >= 0.97: break
    print(f"planted scheme: decode accuracy {a:.3f} after {it + 1} steps", flush=True); return g
TRAIN = HELD = REF = TOL = None
def init(tr, ho, ref, tol):
    global TRAIN, HELD, REF, TOL; TRAIN, HELD, REF, TOL = tr, ho, ref, tol
if __name__ == "__main__":
    run = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0; rng = random.Random(seed); t0 = time.time()
    (D / "ga").mkdir(exist_ok=True); out = D / "ga" / f"{run}_{seed}.json"
    tr, ho = plaintext("latin" if run.startswith("planted") else run)
    ref, tol = reference(); planted = None
    if run.startswith("planted"):
        planted = rand_genome(random.Random(1000 + seed)) if run == "planted" else valid_random(2000 + seed, ho[:6000], ho[6000:]); pg, _, _ = encode(ho, planted, 5); ref = battery({i: p for i, p in enumerate(pg)})
        print("planted target", {n: round(ref[n], 3) for n in NAMES}, flush=True)
    fr = Counter(ch for w in tr for ch in w); rank = [LI[c] for c, _ in fr.most_common() if c in LI]; rank += [i for i in range(26) if i not in rank]
    POP, GEN, ELITE = 160, 120, 8
    pop = [rand_genome(rng, rank) for _ in range(POP)]; hist = []; best = None
    with Pool(int(__import__("os").environ.get("GA_WORKERS", "12")), initializer=init, initargs=(tr, ho, ref, tol)) as pool:
        for gen in range(GEN):
            res = pool.map(evaluate, [(g, gen) for g in pop])
            order = sorted(range(POP), key=lambda i: res[i][0]); bf, bk, ba = res[order[0]]
            if best is None or bf < best[0]: best = (bf, bk, ba, pop[order[0]])
            hist.append(dict(gen=gen, best=bf, k=bk, acc=ba, median=float(np.median([r[0] for r in res]))))
            if gen % 10 == 0 or gen == GEN - 1: print(f"gen {gen:3d} best fitness {bf:.2f} ({bk}/12 in tol, decode acc {ba:.3f}) median {hist[-1]['median']:.2f} | {time.time() - t0:.0f}s", flush=True)
            def tour():
                c = rng.sample(range(POP), 3); return pop[min(c, key=lambda i: res[i][0])]
            new = [pop[i] for i in order[:ELITE]]
            while len(new) < POP: new.append(mutate(cross(tour(), tour(), rng), rng, 0.01))
            pop = new
        g = best[3]; init(tr, ho, ref, tol)
        acc = decode_acc(g, tr, ho); scores, runs = [], []
        for s in range(5):
            pg, _, n = encode(ho, g, 500 + s); b = battery({i: p for i, p in enumerate(pg)}); runs.append(b); scores.append(score(b, ref, tol)[1])
        med = float(np.median(scores))
    res = dict(run=run, seed=seed, best_train_fitness=best[0], best_train_k=best[1], genome=g, held_decode_acc=acc, held_scores=scores, held_median=med,
               held_mean={n: float(np.mean([r[n] for r in runs])) for n in NAMES}, ref=ref, tol=tol, history=hist,
               verdict=("INVALID (not invertible)" if acc < 0.95 else "reproduces" if med >= 11 else "close" if med >= 9 else "fails"))
    if planted:
        res["planted"] = planted
        res["gene_agreement"] = {k: float(np.mean([a == b for a, b in zip(g[k], planted[k])])) if isinstance(g[k], list) else float(g[k] == planted[k]) for k in g}
    json.dump(res, open(out, "w"), indent=1)
    print(f"HELD-OUT: decode accuracy {acc:.3f}; battery per seed {scores} -> median {med}/12 -> {res['verdict']}")
    for n in NAMES: print(f"  {n:20s} scheme {res['held_mean'][n]:8.3f}  target {ref[n]:8.3f}  tol {tol[n]:.3f}")
    print("genome:", json.dumps({k: g[k] for k in ("mode", "perm", "ctx", "lf", "lfp", "ll", "llp", "null", "np")}), f"| {time.time() - t0:.0f}s")
