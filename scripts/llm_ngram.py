"""Stage 1 of the amended mapping search (registration amendment 2026-11-27): solve the one-to-one substitution against the
character 4-gram statistics of every eligible Latin-script Bible, one annealed candidate per language, on the GPU in parallel.
Tables come from the latter half of each Bible's text from Matthew on (the Latin and Finnish streams use the first ~40k words,
so the tables are disjoint from them). python -I; imported by llm_search.py."""
import sys, json, pathlib, collections, hashlib
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
OUT = R / "data/llm/ngram"; OUT.mkdir(parents=True, exist_ok=True)
A = 27; SP = 26; LOWER = "abcdefghijklmnopqrstuvwxyz"; MIN_LETTERS = 200_000; MIN_AZ = 0.99

def lang_text(lang):
    import bible_families as BF
    vs = list(BF.verses(BF.RAW / f"{lang}.xml")); ws = []
    for v in vs[len(vs) // 2:]: ws += BF.words(lang, v)
    return " ".join(ws)

def languages():
    """rule: every Bible file not dropped/syllabic/kept-marks in bible_families, whose normalised latter half has >= 200k letters,
    >= 99% of them a-z. Cached list."""
    f = OUT / "languages.json"
    if f.exists(): return json.load(open(f))
    import bible_families as BF
    out = []
    for p in sorted(BF.RAW.glob("*.xml")):
        lg = p.stem
        if lg in BF.DROP or lg in BF.SYLLABIC or lg in BF.KEEP_MARKS: continue
        t = lang_text(lg).replace(" ", ""); n = len(t)
        if n >= MIN_LETTERS and sum(c in LOWER for c in t) / n >= MIN_AZ: out.append(lg)
    json.dump(out, open(f, "w")); return out

def table(lang):
    """order-4 log-probabilities (nats) over a-z + space, interpolated with order 3/2/1 (fixed weights), shape 27^4."""
    f = OUT / f"T4_{lang}.npy"
    if f.exists(): return np.load(f)
    t = lang_text(lang); s = np.array([SP if c == " " else ord(c) - 97 for c in " " + t + " " if c == " " or c in LOWER], dtype=np.int64)
    c1 = np.bincount(s, minlength=A).astype(float) + 0.5; p1 = c1 / c1.sum()
    def cond(order):
        idx = np.zeros(len(s) - order + 1, dtype=np.int64)
        for k in range(order): idx = idx * A + s[k:len(s) - order + 1 + k]
        c = np.bincount(idx, minlength=A ** order).astype(float).reshape(-1, A); return c, c.sum(1, keepdims=True)
    c2, n2 = cond(2); c3, n3 = cond(3); c4, n4 = cond(4)
    p2 = (c2 + 1.0 * p1) / (n2 + 1.0)                                         # (27, 27)
    p3 = (c3 + 2.0 * np.tile(p2, (A, 1))) / (n3 + 2.0)                         # (729, 27): context ab -> back off to b
    p4 = (c4 + 2.0 * np.tile(p3, (A, 1))) / (n4 + 2.0)                         # (19683, 27)
    T = np.log(p4).reshape(-1).astype(np.float32); np.save(f, T); return T

def cipher_counts(text_syms, k):
    """text_syms: int array of cipher symbols 0..k-1, with k = space. Unique 4-grams and counts."""
    s = np.asarray(text_syms, dtype=np.int64); B = k + 1
    idx = ((s[:-3] * B + s[1:-2]) * B + s[2:-1]) * B + s[3:]
    u, c = np.unique(idx, return_counts=True); q = np.stack([u // B ** 3, (u // B ** 2) % B, (u // B) % B, u % B], 1)
    return q, c

def anneal(q, cnt, k, langs, inits, steps=20000, t0=3.0, t1=0.02, seed=0):
    """parallel annealing, one chain per (language, init). State: a permutation of 26 letters over 26 slots; slots 0..k-1 are
    the cipher symbols, the rest unused letters. Move: swap slot i (a symbol) with any other slot. Score = sum cnt * logP4,
    temperature in nats per 1000 characters. Returns per chain (best score per char, best slot assignment)."""
    import torch
    dev = "cuda"; g = torch.Generator(device=dev).manual_seed(seed)
    Tf = torch.cat([torch.from_numpy(table(l)) for l in langs]).to(dev)                      # (L * 27^4,) flat
    chains = [(li, ini) for li in range(len(langs)) for ini in inits[li]]; C = len(chains)
    lang_of = torch.tensor([li for li, _ in chains], device=dev)
    S = torch.tensor([ini for _, ini in chains], device=dev)                                 # (C, 26) letters per slot
    qt = torch.from_numpy(q).to(dev); ct = torch.from_numpy(cnt).float().to(dev); N = float(cnt.sum())
    def score(S):
        full = torch.cat([S[:, :k], torch.full((S.shape[0], 1), SP, device=dev, dtype=S.dtype)], 1)   # symbol k = space
        L = full[:, qt]                                                                          # (C, n, 4)
        idx = ((L[..., 0] * A + L[..., 1]) * A + L[..., 2]) * A + L[..., 3]
        return (Tf[lang_of[:, None] * A ** 4 + idx] * ct).sum(1)
    with torch.no_grad():
        cur = score(S); best, bestS = cur.clone(), S.clone(); ar = torch.arange(C, device=dev)
        for it in range(steps):
            temp = t0 * (t1 / t0) ** (it / steps) * N / 1000
            i = torch.randint(0, k, (C,), device=dev, generator=g); j = torch.randint(0, 25, (C,), device=dev, generator=g); j = j + (j >= i)
            S2 = S.clone(); a, b = S2[ar, i].clone(), S2[ar, j].clone(); S2[ar, i] = b; S2[ar, j] = a
            new = score(S2); acc = (new > cur) | (torch.rand(C, device=dev, generator=g) < torch.exp((new - cur) / temp))
            S = torch.where(acc[:, None], S2, S); cur = torch.where(acc, new, cur)
            up = cur > best; best = torch.where(up, cur, best); bestS = torch.where(up[:, None], S, bestS)
    out = collections.defaultdict(list)
    for c, (li, _) in enumerate(chains): out[langs[li]].append((float(best[c]) / N, bestS[c].tolist()))
    return {l: max(v) for l, v in out.items()}

def rank_init(lang, freq_rank_syms):
    """slot assignment: the r-th most frequent cipher symbol gets the language's r-th most frequent letter."""
    t = lang_text(lang).replace(" ", ""); c = collections.Counter(ch for ch in t if ch in LOWER)
    order = [ch for ch, _ in c.most_common()] + [ch for ch in LOWER if ch not in c]
    return [ord(ch) - 97 for ch in order]
