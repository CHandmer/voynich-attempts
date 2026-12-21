"""Decipherment solver (pre-registered 2026-11-20 in NOTES: stage gates on positive controls). Model class: the cipher glyph stream is cut into
units (glyphs + m BPE merges); each unit maps to one plaintext letter or to null (many-to-one: substitution, homophonic, verbose, nulls).
Word spaces are kept as word boundaries. Objective: log P_LM5(decoded text) - log Q(decoded text), Q the decoded text's own unigram letter distribution (rewards
predictability beyond letter frequency; few-letter degenerate outputs gain nothing), maximised by GPU simulated annealing with parallel restarts.
Primary statistic L: length-weighted lexicon-hit rate of held-out decoded tokens of >= 4 letters.
  python scripts/decipher.py stage N   -> data/decipher/stageN.json"""
import sys, json, math, random, pathlib, re, time
import numpy as np, torch
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; OUT = D / "decipher"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import multilang_stats as M
dev = torch.device("cuda")
ORDER = 5
# ---------------------------------------------------------------- language data
def clean(ws, fold=True):
    out = []
    for w in ws:
        if fold: w = w.replace("j", "i").replace("v", "u")
        w = re.sub(r"[^a-z]", "", w)
        if w: out.append(w)
    return out
def vulgate():
    import xml.etree.ElementTree as ET
    root = ET.parse(D / "corpora/bible/raw/Latin.xml").getroot()
    return clean(M.norm_words(" ".join((s.text or "") for s in root.iter("seg"))))
def corpus(name):
    C = M.corpora(10 ** 9); k = [k for k in C if name in k]; assert len(k) == 1, (name, k); return C[k[0]]
LEXF = ["lat_apicius", "lat_bened", "lat_celsus5", "lat_earle_plants", "lat_litany"]
def lexicon():
    lex = set(clean(corpus("Descartes+Pliny")))
    for f in LEXF: lex |= set(clean(M.norm_words(open(D / f"corpora/genre/{f}.txt", encoding="utf-8").read())))
    return lex
class LM:
    """dense interpolated absolute-discount character n-gram model over alphabet + '<' (pad/BOS) + '>' (EOS); log-ratio vs unigram"""
    def __init__(self, words, alphabet=None, d=0.75):
        self.alpha = alphabet or sorted({c for w in words for c in w}); self.V = len(self.alpha) + 2; self.BOS = self.V - 2; self.EOS = self.V - 1
        ix = {c: i for i, c in enumerate(self.alpha)}; V = self.V
        seqs = [[self.BOS] * (ORDER - 1) + [ix[c] for c in w if c in ix] + [self.EOS] for w in words]
        grams = np.concatenate([np.lib.stride_tricks.sliding_window_view(np.array(s), ORDER) for s in seqs if len(s) >= ORDER])
        P = None
        for n in range(1, ORDER + 1):
            g = grams[:, ORDER - n:]; flat = np.zeros(V ** n)
            np.add.at(flat, np.ravel_multi_index(g.T, (V,) * n), 1); c = flat.reshape(V ** (n - 1), V)
            if n == 1:
                c = c + 0.5; c[:, self.BOS] = 0; P = c / c.sum(1, keepdims=True); self.uni = P[0].copy(); continue
            tot = c.sum(1, keepdims=True); nz = (c > 0).sum(1, keepdims=True)
            lower = np.tile(P, (V, 1))           # history h = (h1, h'), lower order uses h'
            with np.errstate(invalid="ignore", divide="ignore"):
                Pn = np.where(tot > 0, (np.maximum(c - d, 0) + d * nz * lower) / np.maximum(tot, 1), lower)
            P = Pn
        P[:, self.BOS] = 1e-12; P = P / P.sum(1, keepdims=True)
        u = self.uni.copy(); u[self.BOS] = 1
        self.table = torch.tensor(np.log(P), dtype=torch.float32, device=dev).reshape(-1)   # flat index over V^ORDER (plain log P)
        self.ix = ix
# ---------------------------------------------------------------- cipher-side units
def bpe(words, m):
    """words: list of tuples of glyph ids. Returns merges and segmenter. Merges are learned over within-word adjacent pairs, by frequency."""
    cw = Counter(words); segs = {w: list(w) for w in cw}; merges = []
    for _ in range(m):
        pc = Counter()
        for w, s in segs.items():
            for a, b in zip(s, s[1:]): pc[(a, b)] += cw[w]
        if not pc: break
        (a, b), n = pc.most_common(1)[0]
        if n < 20: break
        new = (a, b); merges.append(new)
        for w, s in segs.items():
            i, o = 0, []
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b: o.append(new); i += 2
                else: o.append(s[i]); i += 1
            segs[w] = o
    return merges
def segment(w, merges):
    s = list(w)
    for a, b in merges:
        i, o = 0, []
        while i < len(s):
            if i + 1 < len(s) and s[i] == a and s[i + 1] == b: o.append((a, b)); i += 2
            else: o.append(s[i]); i += 1
        s = o
    return s
class Problem:
    def __init__(self, train_words, merges, maxlen=16):
        self.merges = merges; segs = {}
        for w in train_words:
            if w not in segs: segs[w] = segment(w, merges)
        units = Counter(u for w in train_words for u in segs[w]); self.units = [u for u, _ in units.most_common()]
        self.uid = {u: i for i, u in enumerate(self.units)}; self.ufreq = np.array([units[u] for u in self.units], float)
        cw = Counter(w for w in train_words if len(segs[w]) <= maxlen); types = list(cw)
        L = max(len(segs[w]) for w in types); self.U = len(self.units)
        A = np.full((len(types), L), self.U, np.int64)            # pad id U maps to null
        for r, w in enumerate(types): A[r, :len(segs[w])] = [self.uid[u] for u in segs[w]]
        self.A = torch.tensor(A, device=dev); self.cnt = torch.tensor([cw[w] for w in types], dtype=torch.float32, device=dev); self.L = L
        self.ntok = float(self.cnt.sum())
def score(keys, prob, lm, chunk=None):
    """keys: (B, U) long, values 0..V-3 letters or NULL=lm.BOS (we use the BOS id as the null marker, never emitted). Returns (B,) objective."""
    B = keys.shape[0]; V = lm.V; NULL = lm.BOS
    U = prob.U; pad = torch.full((B, 1), NULL, device=dev, dtype=keys.dtype)
    k1 = torch.cat([keys[:, :U], pad], 1); k2 = torch.cat([keys[:, U:], pad], 1)   # each unit -> primary letter + optional second letter
    out = torch.zeros(B, device=dev); chunk = chunk or max(1, int(4e7 // (prob.A.numel() + 1)))
    for s in range(0, B, chunk):
        a1, a2 = k1[s:s + chunk], k2[s:s + chunk]; b = a1.shape[0]
        dec = torch.stack([a1[:, prob.A], a2[:, prob.A]], -1).flatten(-2)  # (b, T, 2L)
        keep = dec != NULL; n = keep.sum(-1)                               # (b, T)
        order = torch.argsort((~keep).to(torch.int8), dim=-1, stable=True); dec = torch.gather(dec, -1, order)
        LL = dec.shape[-1]; pos = torch.arange(LL, device=dev); dec = torch.where(pos < n[..., None], dec, torch.full_like(dec, lm.EOS))
        seq = torch.cat([torch.full(dec.shape[:-1] + (ORDER - 1,), lm.BOS, device=dev, dtype=dec.dtype), dec,
                         torch.full(dec.shape[:-1] + (1,), lm.EOS, device=dev, dtype=dec.dtype)], -1)
        win = seq.unfold(-1, ORDER, 1)                                     # (b, T, L+1, ORDER)
        idx = torch.zeros(win.shape[:-1], device=dev, dtype=torch.long)
        for j in range(ORDER): idx = idx * V + win[..., j]
        lp = lm.table[idx]; valid = torch.arange(LL + 1, device=dev) <= n[..., None]   # letters + the one EOS
        per = (lp * valid).sum(-1) - 30.0 * (n == 0)                        # an all-null word is forbidden in effect
        # objective = log P_LM(text) - log Q(text), Q = the decoded text's own unigram letter distribution (incl. EOS):
        # rewards predictability beyond letter frequencies; degenerate few-letter outputs gain nothing
        tgt = seq[..., ORDER - 1:]; w = (valid * prob.cnt[None, :, None]).reshape(b, -1)
        qc = torch.zeros(b, V, device=dev).scatter_add_(1, tgt.reshape(b, -1), w); N = qc.sum(1, keepdim=True)
        ent = -(qc * torch.log(qc.clamp_min(1e-9) / N)).sum(1)              # = -sum log Q over all emitted symbols
        out[s:s + chunk] = (per * prob.cnt).sum(-1) + ent
    return out
def anneal(prob, lm, restarts=256, props=8, steps=3000, null_p=0.04, seed=0, log=None, p2=0.25, init_key=None):
    """init_key (optional, solver v2): a (2U,) start key placed in a quarter of the restarts; default path unchanged when None"""
    g = torch.Generator(device=dev); g.manual_seed(seed); nl = lm.V - 2; NULL = lm.BOS; U = prob.U
    # init: half by frequency rank (homophonic-style proportional allocation), half random
    lf = lm.uni[:nl] / lm.uni[:nl].sum(); cum = np.cumsum(lf); uf = prob.ufreq / prob.ufreq.sum(); cu = np.cumsum(uf) - uf / 2
    rank_lf = np.argsort(-lf); cl = np.cumsum(lf[rank_lf]); init = rank_lf[np.minimum(np.searchsorted(cl, cu), nl - 1)]
    keys = torch.randint(0, nl, (restarts, U), device=dev, generator=g); keys[: restarts // 2] = torch.tensor(init, device=dev)
    keys = torch.cat([keys, torch.full((restarts, U), NULL, device=dev, dtype=keys.dtype)], 1)   # second letters start null
    if init_key is not None: keys[restarts // 2: restarts // 2 + restarts // 4] = torch.as_tensor(init_key, device=dev, dtype=keys.dtype)
    cur = score(keys, prob, lm); T0 = None; best = cur.clone(); bestk = keys.clone()
    for t in range(steps):
        cand = keys.repeat_interleave(props, 0); nc = cand.shape[0]; r = torch.arange(nc, device=dev)
        sec = torch.rand(nc, device=dev, generator=g) < p2
        u = torch.randint(0, U, (nc,), device=dev, generator=g) + U * sec
        v = torch.randint(0, nl, (nc,), device=dev, generator=g)
        pn = torch.where(sec, torch.full((nc,), 0.5, device=dev), torch.full((nc,), null_p, device=dev))
        v = torch.where(torch.rand(nc, device=dev, generator=g) < pn, torch.full_like(v, NULL), v)
        cand[r, u] = v; sc = score(cand, prob, lm).view(restarts, props); bs, bi = sc.max(1)
        if T0 is None: T0 = float((cur - bs).abs().median()) + 1e-3     # adaptive: typical size of one move's score change
        T = T0 * (1 - t / steps) ** 2 + 1e-6
        acc = (bs > cur) | (torch.rand(restarts, device=dev, generator=g) < torch.exp((bs - cur) / T))
        newk = cand.view(restarts, props, 2 * U)[torch.arange(restarts, device=dev), bi]
        keys = torch.where(acc[:, None], newk, keys); cur = torch.where(acc, bs, cur)
        imp = cur > best; best = torch.where(imp, cur, best); bestk = torch.where(imp[:, None], keys, bestk)
        if log and t % 500 == 0: log(f"    step {t} best {best.max().item() / prob.ntok:.3f}/token")
    order = torch.argsort(best, descending=True)[:8]                     # polish the 8 best restarts exhaustively
    res = [polish(bestk[i].clone(), float(best[i]), prob, lm) for i in order.tolist()]
    k, sc = max(res, key=lambda x: x[1]); return k.cpu().numpy(), sc / prob.ntok
def polish(key, cur, prob, lm, maxit=200):
    """steepest ascent over every single change (any unit slot, primary or second letter, to any letter or null) until none helps"""
    nl = lm.V - 2; NULL = lm.BOS; S = key.numel(); vals = torch.arange(nl + 1, device=dev); vals[-1] = NULL
    for _ in range(maxit):
        cand = key.repeat(S * (nl + 1), 1); r = torch.arange(cand.shape[0], device=dev)
        cand[r, r // (nl + 1)] = vals.repeat(S); sc = score(cand, prob, lm); j = int(sc.argmax())
        if float(sc[j]) <= cur + 1e-4: break
        key, cur = cand[j].clone(), float(sc[j])
    return key, cur
def decode_words(words, key, prob, lm):
    inv = lm.alpha; out = []
    for w in words:
        s = segment(w, prob.merges); o = []
        for u in s:
            k = prob.uid.get(u)
            if k is None: continue                                        # unseen unit: drop
            for c in (key[k], key[prob.U + k]):
                if c < lm.V - 2: o.append(inv[c])
        out.append("".join(o))
    return out
def L_stat(decoded, lex):
    num = sum(len(w) for w in decoded if len(w) >= 4 and w in lex); den = sum(len(w) for w in decoded if len(w) >= 4)
    return num / den if den else 0.0
# ---------------------------------------------------------------- positive-control ciphers
def encipher(words, stage, seed=0):
    rng = random.Random(seed); letters = sorted({c for w in words for c in w}); freq = Counter("".join(words))
    if stage == 1:
        sym = rng.sample(range(26), len(letters)); code = {c: [(s,)] for c, s in zip(letters, sym)}; nulls = []; noise = 0
    elif stage == 2:
        n = {c: 1 for c in letters}; extra = 36 - len(letters)
        for c, _ in freq.most_common():
            if extra == 0: break
            add = min(2, extra) if freq[c] > 0.07 * sum(freq.values()) else 1; n[c] += add; extra -= add
        pool = rng.sample(range(36), 36); code = {}
        for c in letters: code[c] = [(pool.pop(),) for _ in range(n[c])]
        nulls = []; noise = 0
    else:
        allc = [(g,) for g in range(20)] + [(a, b) for a in range(20) for b in range(20)]
        singles = rng.sample(allc[:20], 8); doubles = rng.sample(allc[20:], 40); pool = singles + doubles; rng.shuffle(pool)
        code = {c: [pool.pop()] for c in letters}
        if stage == 4:
            for c, _ in freq.most_common(5): code[c].append(pool.pop())
            nulls = [20, 21]; noise = 0.07
        else: nulls = []; noise = 0
    out = []
    for w in words:
        g = []
        for c in w:
            g += list(rng.choice(code[c]))
            if nulls and rng.random() < 0.05: g.append(rng.choice(nulls))
        if noise:
            h = []
            for x in g:
                r = rng.random()
                if r < noise * 4 / 7: h.append(rng.randrange(22))
                elif r < noise * 5.5 / 7: continue
                elif r < noise: h += [x, rng.randrange(22)]
                else: h.append(x)
            g = h
        if g: out.append(tuple(g))
    return out, {str(k): v for k, v in code.items()}
def gibberish(cwords, seed=0):
    """glyph-trigram model trained on the ciphertext itself, sampled word by word to the same token count"""
    rng = random.Random(seed); B, E = -1, -2; tri = {}
    for w in cwords:
        s = [B, B] + list(w) + [E]
        for a, b, c in zip(s, s[1:], s[2:]): tri.setdefault((a, b), Counter())[c] += 1
    samp = {k: (list(v), np.cumsum(list(v.values()))) for k, v in tri.items()}
    out = []
    while len(out) < len(cwords):
        a, b, w = B, B, []
        while True:
            ks, cs = samp[(a, b)]; c = ks[int(np.searchsorted(cs, rng.random() * cs[-1], side="right"))]
            if c == E or len(w) > 25: break
            w.append(c); a, b = b, c
        if w: out.append(tuple(w))
    return out
def solve(cwords, lm, lex, mgrid=(0, 20, 40, 80), log=print, truth=None, steps=4000):
    h = len(cwords) // 2; tr, te = cwords[:h], cwords[h:]; res = {}
    for m in mgrid:
        t0 = time.time(); merges = bpe(tr, m); prob = Problem(tr, merges); key, obj = anneal(prob, lm, steps=steps, log=log)
        dec = decode_words(te, key, prob, lm); Lv = L_stat(dec, lex); r = dict(m=m, units=prob.U, obj=obj, L=Lv, sample=" ".join(dec[:30]))
        if truth is not None: r["word_acc"] = float(np.mean([a == b for a, b in zip(dec, truth[h:])]))
        log(f"  m={m:3d} units {prob.U:4d} obj {obj:.3f} L {Lv:.3f} {('acc %.3f' % r['word_acc']) if truth is not None else ''} ({time.time() - t0:.0f}s) | {r['sample'][:110]}")
        res[m] = r
    return res
if __name__ == "__main__":
    st = int(sys.argv[2]) if sys.argv[1] == "stage" else None
    t0 = time.time(); vul = vulgate(); lm = LM(vul); lex = lexicon()
    plain = clean(corpus("lat_med_herbal")); h = len(plain) // 2
    print(f"LM: Vulgate {len(vul)} words, alphabet {''.join(lm.alpha)} | lexicon {len(lex)} types | plaintext {len(plain)} words ({time.time() - t0:.0f}s)")
    ceil = L_stat(plain[h:], lex); print(f"ceiling L (true held-out plaintext vs lexicon) = {ceil:.3f}")
    if st:
        cw, code = encipher(plain, st, seed=st); truth = plain if st < 4 else None
        print(f"stage {st}: {len(cw)} cipher words, glyph h2 {M.stats([''.join(chr(65 + g) for g in w) for w in cw[:15000]])['h2']:.2f}")
        rc = solve(cw, lm, lex, truth=truth); gw = gibberish(cw, seed=st); print("  gibberish control:"); rg = solve(gw, lm, lex)
        Lc = max(r["L"] for r in rc.values()); Lg = max(r["L"] for r in rg.values()); ok = Lc >= 0.40 and Lc - Lg >= 0.20
        print(f"STAGE {st}: L cipher {Lc:.3f} control {Lg:.3f} ceiling {ceil:.3f} -> {'PASS' if ok else 'FAIL'}")
        json.dump(dict(stage=st, ceiling=ceil, cipher=rc, control=rg, L_cipher=Lc, L_control=Lg, passed=ok), open(OUT / f"stage{st}.json", "w"), indent=1)
    if sys.argv[1] == "stage5":
        # language selection (registered): the stage-4 cipher decoded under 6 LMs; m fixed at 20 (fixed before stage 4 was seen);
        # non-Latin: LM on the first 75% of the corpus, lexicon from the last 25%; z against 5 gibberish draws per language
        cw, _ = encipher(plain, 4, seed=4); gws = [gibberish(cw, seed=100 + j) for j in range(5)]; res = {}
        LANGS = [("Latin", None), ("Italian", "Italian (Dante)"), ("Middle High German", "(gmh)"), ("Old Czech", "(ces_old)"),
                 ("Old Occitan", "(oci_old)"), ("Old Catalan", "(cat_med)")]
        for name, key in LANGS:
            if key is None: lmx, lexx = lm, lex
            else:
                ws = clean(corpus(key), fold=False); k = int(len(ws) * 0.75); lmx = LM(ws[:k]); lexx = set(ws[k:])
            def one(c):
                h_ = len(c) // 2; prob = Problem(c[:h_], bpe(c[:h_], 20)); key_, obj = anneal(prob, lmx, steps=4000)
                return L_stat(decode_words(c[h_:], key_, prob, lmx), lexx), " ".join(decode_words(c[h_:h_ + 20], key_, prob, lmx))
            Lc, smp = one(cw); Lg = [one(g)[0] for g in gws]; z = (Lc - np.mean(Lg)) / (np.std(Lg, ddof=1) + 1e-6)
            res[name] = dict(L=Lc, L_gib=Lg, z=float(z), sample=smp); print(f"  {name:20s} L {Lc:.3f} gibberish {np.mean(Lg):.3f}±{np.std(Lg, ddof=1):.3f} z {z:.1f} | {smp[:90]}", flush=True)
        best = max(res, key=lambda k: res[k]["z"]); print(f"STAGE 5: highest z = {best} -> {'PASS' if best == 'Latin' else 'FAIL'}")
        json.dump(dict(langs=res, best=best, passed=best == "Latin"), open(OUT / "stage5.json", "w"), indent=1)
