"""Own planted ciphers for solver v2 development (menu rank 1). Each returns (cipher words as strings over a-v, plaintext words,
touched flags (noise hit the word), true code-group strings). Glyph alphabet: 22 symbols a..v; nulls are glyphs 20,21 (u,v).
Families (reports/solver_design.md): stage4 (verbose 1-2 glyph groups + 5 homophones + 5% nulls), slot (positional tables I/M/F
drawn from ONE overlapping glyph pool), codeword (top-N words -> 2-glyph codewords, rest stage-4 code). Noise: substitution 4/7,
deletion 1.5/7, insertion 1.5/7 of the rate, per glyph (the decipher.encipher recipe)."""
import random
from collections import Counter
A = "abcdefghijklmnopqrstuv"
def _noise(g, rng, noise):
    h = []
    for x in g:
        r = rng.random()
        if r < noise * 4 / 7: h.append(rng.randrange(22))
        elif r < noise * 5.5 / 7: continue
        elif r < noise: h += [x, rng.randrange(22)]
        else: h.append(x)
    return h
def _groups(rng):
    allc = [(g,) for g in range(20)] + [(a, b) for a in range(20) for b in range(20)]
    pool = rng.sample(allc[:20], 8) + rng.sample(allc[20:], 40); rng.shuffle(pool); return pool
def _emit(words, enc, rng, noise, nulls):
    out, truth, touched = [], [], []
    for w in words:
        g = enc(w)
        if nulls:
            h = []
            for x in g:
                h += list(x)
                if rng.random() < nulls: h.append(rng.choice([20, 21]))
            g = h
        else: g = [y for x in g for y in x]
        n = _noise(g, rng, noise) if noise else g
        if n: out.append("".join(A[x] for x in n)); truth.append(w); touched.append(n != g)
    return out, truth, touched
def stage4(words, seed=4, noise=0.0, homophones=5, nulls=0.05):
    rng = random.Random(seed); letters = sorted({c for w in words for c in w}); freq = Counter("".join(words)); pool = _groups(rng)
    code = {c: [pool.pop()] for c in letters}
    for c, _ in freq.most_common(homophones): code[c].append(pool.pop())
    enc = lambda w: [rng.choice(code[c]) for c in w]
    groups = {"".join(A[x] for x in g) for v in code.values() for g in v} | ({"u", "v"} if nulls else set())
    return (*_emit(words, enc, rng, noise, nulls), groups)
def slot(words, seed=5, noise=0.0, nulls=0.0):
    """three positional tables (first letter, middle letters, last letter; one-letter words use the first table), each mapping
    every letter to a 1-2 glyph group drawn independently from the same 20-glyph pool: the same group means different letters in
    different slots, so slot-blind (merged) units must fail"""
    rng = random.Random(seed); letters = sorted({c for w in words for c in w}); T = {}
    for s in "IMF":
        pool = _groups(rng); T[s] = {c: pool.pop() for c in letters}
    def enc(w):
        return [T["I" if i == 0 else "F" if i == len(w) - 1 else "M"][c] for i, c in enumerate(w)]
    groups = {(s, "".join(A[x] for x in g)) for s in T for g in T[s].values()}
    return (*_emit(words, enc, rng, noise, nulls), groups)
def codeword(words, seed=6, noise=0.0, top=40):
    """nomenclator: the top-N plaintext words become fixed 2-glyph codewords; other words use the stage-4 letter code"""
    rng = random.Random(seed); letters = sorted({c for w in words for c in w}); freq = Counter("".join(words)); pool = _groups(rng)
    code = {c: [pool.pop()] for c in letters}
    for c, _ in freq.most_common(5): code[c].append(pool.pop())
    topw = [w for w, _ in Counter(words).most_common(top)]; cw = {}
    used = {"".join(A[x] for x in g) for v in code.values() for g in v}
    for w in topw:
        while True:
            g = (rng.randrange(20), rng.randrange(20), rng.randrange(20))
            if "".join(A[x] for x in g) not in used: used.add("".join(A[x] for x in g)); cw[w] = [g]; break
    enc = lambda w: cw[w] if w in cw else [rng.choice(code[c]) for c in w]
    groups = {"".join(A[x] for x in g) for v in code.values() for g in v}
    return (*_emit(words, enc, rng, noise, 0.05), groups | {"u", "v"})
def _letter_code(words, rng):
    letters = sorted({c for w in words for c in w}); pool = _groups(rng); return {c: pool.pop() for c in letters}
def transpo(words, seed=11, width=7):
    """out-of-family decoy: columnar transposition of the plaintext letter stream (key of `width` columns), re-cut to the
    original word lengths, then a fixed verbose letter code. No simple-substitution reading exists."""
    rng = random.Random(seed); s = "".join(words); order = rng.sample(range(width), width)
    t = "".join(s[c::width] for c in order); out, i = [], 0
    for w in words: out.append(t[i:i + len(w)]); i += len(w)
    code = _letter_code(words, rng); enc = lambda w: [code[c] for c in w]
    return (*_emit(out, enc, rng, 0.0, 0.0), set())
def poly(words, seed=12, period=4):
    """out-of-family decoy: periodic polyalphabetic shift (period 4) over the letter stream, then a fixed verbose letter code"""
    rng = random.Random(seed); letters = sorted({c for w in words for c in w}); ix = {c: i for i, c in enumerate(letters)}
    key = [rng.randrange(1, len(letters)) for _ in range(period)]; out, k = [], 0
    for w in words:
        o = ""
        for c in w: o += letters[(ix[c] + key[k % period]) % len(letters)]; k += 1
        out.append(o)
    code = _letter_code(words, rng); enc = lambda w: [code[c] for c in w]
    return (*_emit(out, enc, rng, 0.0, 0.0), set())

def verbose3(words, seed=13, noise=0.0, homophones=5, nulls=0.05, n1=5, n2=12):
    """bank-like verbose code: groups of 1-3 glyphs (n1 singles, n2 doubles, the rest triples) over 20 glyphs, plus
    homophones and null glyphs u, v. Some true 3-glyph groups are concatenations of shorter true groups, as can happen
    in the bank."""
    rng = random.Random(seed); letters = sorted({c for w in words for c in w}); freq = Counter("".join(words))
    need = len(letters) + homophones; n3 = need - n1 - n2
    g1 = rng.sample([(g,) for g in range(20)], n1); g2 = rng.sample([(a, b) for a in range(20) for b in range(20)], n2)
    g3 = rng.sample([(a, b, c) for a in range(20) for b in range(20) for c in range(20)], n3); pool = g1 + g2 + g3; rng.shuffle(pool)
    code = {c: [pool.pop()] for c in letters}
    for c, _ in freq.most_common(homophones): code[c].append(pool.pop())
    enc = lambda w: [rng.choice(code[c]) for c in w]
    groups = {"".join(A[x] for x in g) for v in code.values() for g in v} | ({"u", "v"} if nulls else set())
    return (*_emit(words, enc, rng, noise, nulls), groups)
EVA_UNITS = ["cth", "ckh", "cph", "cfh", "ch", "sh"] + list("qoainrlsdyektpfmg")   # bank README alphabet, longest match first
def eva_to_glyphs(w):
    """EVA word -> one symbol per glyph unit (longest match), or None if it has characters outside the 23 units"""
    out, i = [], 0
    while i < len(w):
        for u in EVA_UNITS:
            if w.startswith(u, i): out.append("abcdefghijklmnopqrstuvw"[EVA_UNITS.index(u)]); i += len(u); break
        else: return None
    return "".join(out)
def generator(words, which=2, seed=21):
    """meaningless-generator null: the 2026-11-18 shootout generators (G1 word bigram, G2 self-citation, G3 table-and-grille),
    trained on ZL train folios, output flattened and converted to 23 glyph symbols. `words` is ignored (no plaintext)."""
    import shootout as SH
    pages = {1: SH.G1, 2: SH.G2, 3: SH.G3}[which](seed); out = []
    while len(out) < 8000:
        for k in sorted(pages):
            for l in pages[k]:
                for w in l:
                    g = eva_to_glyphs(w)
                    if g: out.append(g)
        seed += 1; pages = {1: SH.G1, 2: SH.G2, 3: SH.G3}[which](seed)
    return out, [None] * len(out), [False] * len(out), set()
ABBREV = [("que", "q"), ("rum", "r"), ("um", "u"), ("us", "s"), ("per", "p"), ("pro", "p")]
def abbreviate(words, rng, rate=0.5):
    """period-style suspensions/contractions, applied to word endings (or 'per'/'pro' prefixes) at `rate`; the abbreviated word
    is the reference, as in the bank (which keeps the scribe's contractions)"""
    out = []
    for w in words:
        for a, b in ABBREV:
            if len(w) > len(a) + 1 and rng.random() < rate:
                if a in ("per", "pro") and w.startswith(a): w = b + w[len(a):]; break
                if a not in ("per", "pro") and w.endswith(a): w = w[:-len(a)] + b; break
        out.append(w)
    return out
def mixture(words, seed=31, homophones=10, null_words=0.05, digraphs=10, abbrev=0.0, noise=0.0):
    """two-family mixture plant (brief: 'a verbose cipher whose output is then partly homophonic'): verbose 1-3 glyph groups
    for letters AND for the top `digraphs` plaintext digraphs (greedy longest-match parse), `homophones` extra groups for the
    most frequent units, 5% null glyphs, and null WORDS (random 2-5 glyph words with no plaintext, truth None) inserted at rate
    `null_words`. Optional period abbreviations (abbrev = rate)."""
    rng = random.Random(seed)
    if abbrev: words = abbreviate(words, rng, abbrev)
    dg = [g for g, _ in Counter(w[i:i + 2] for w in words for i in range(len(w) - 1)).most_common(digraphs)]
    def parse(w):
        out, i = [], 0
        while i < len(w):
            if w[i:i + 2] in dg: out.append(w[i:i + 2]); i += 2
            else: out.append(w[i]); i += 1
        return out
    units = sorted({u for w in words for u in parse(w)}); freq = Counter(u for w in words for u in parse(w))
    need = len(units) + homophones
    g1 = rng.sample([(g,) for g in range(20)], 5); g2 = rng.sample([(a, b) for a in range(20) for b in range(20)], 20)
    g3 = rng.sample([(a, b, c) for a in range(20) for b in range(20) for c in range(20)], need - 25); pool = g1 + g2 + g3; rng.shuffle(pool)
    code = {u: [pool.pop()] for u in units}
    for u, _ in freq.most_common(homophones): code[u].append(pool.pop())
    enc = lambda w: [rng.choice(code[u]) for u in parse(w)]
    cw, truth, touched = _emit(words, enc, rng, noise, 0.05)
    out_c, out_t, out_x = [], [], []
    for c, t, x in zip(cw, truth, touched):
        if rng.random() < null_words:
            out_c.append("".join(A[rng.randrange(20)] for _ in range(rng.randint(2, 5)))); out_t.append(None); out_x.append(False)
        out_c.append(c); out_t.append(t); out_x.append(x)
    groups = {"".join(A[x] for x in g) for v in code.values() for g in v} | {"u", "v"}
    return out_c, out_t, out_x, groups
