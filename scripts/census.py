"""Pattern census (registered: reports/census_registration.md, NOTES 2026-11-26). Rows are functions below; never edit a row after
its VMS value has been seen -- add a new id and mark the old one superseded in SUPERSEDED.
Usage: python -I census.py texts            build and cache all comparison texts (data/census_texts.pkl)
       python -I census.py controls         every row on every comparison text + null self-tests on all texts incl. VMS
       python -I census.py vms              VMS cells (rows whose self-tests passed)
       python -I census.py takahashi ROW..  Takahashi replication of candidate rows
-> data/out_census.json
Clarification (before any run): every row is expressed as per-page terms (obs num/den, null num/den averaged over K draws of the
full-text null); the page bootstrap resamples those terms, also for cross-page rows (instead of recomputing with K=5)."""
import sys, json, random, pathlib, collections, math, pickle, subprocess, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
OUT = R / "data/out_census.json"; CACHE = R / "data/census_texts.pkl"
K, KS, NB, LPP, WID = 20, 5, 200, 29, 51
SEEDS = range(301, 306)
NATS = ["English", "Latin", "Italian", "German", "Spanish", "Finnish", "Turkish", "Hungarian", "Maori", "Shona"]
DICE = ["D0", "Davoid", "Dpersev", "Ddrift"]
DREG_S = 0.1   # 2026-12-03 batch 5: fitted by scripts/census_dreg_fit.py (W6 only, grid step 0.1), frozen

# ---------------------------------------------------------------- texts
# page = dict(lines=[[w..]..], pstart=[bool..], labels=[w..], meta=dict(sec, lang, hand, quire, side))
def vms_pages(src="ZL"):
    import byear_curB2 as B
    if src == "ZL": F = B.ZL
    else:
        from ivtff_parser import RAW_DIR, parse_ivtff; F = parse_ivtff(RAW_DIR / "VT0e-n.txt")
    out = []
    for f in F:
        P = [l for l in f.loci if l.locus_type == "P" and l.words]
        if not P: continue
        m = f.meta
        out.append(dict(lines=[list(l.words) for l in P], pstart=[bool(l.is_para_start) for l in P],
                        labels=[w for l in f.loci if l.locus_type == "L" for w in l.words],
                        meta=dict(sec=m.get("I"), lang=m.get("L"), hand=m.get("H"), quire=m.get("Q"), side=f.folio_id[-1], folio=f.folio_id)))
    return out
def stretch_meta(pages, V):
    n, nv = len(pages), len(V)
    for i, p in enumerate(pages):
        m = dict(V[min(nv - 1, i * nv // n)]["meta"]); m["side"] = "r" if i % 2 == 0 else "v"; m.pop("folio", None); p["meta"] = m
        p.setdefault("labels", []); p.setdefault("pstart", [False] * len(p["lines"]))
    return pages
def ntok(V): return sum(len(l) for p in V for l in p["lines"])
def wrap(words):
    lines, cur, w = [], [], 0
    for x in words:
        if cur and w + 1 + len(x) > WID: lines.append(cur); cur, w = [], 0
        w += len(x) + (1 if cur else 0); cur.append(x)
    if cur: lines.append(cur)
    return lines
def bible(lang, V):
    import bible_families as BF
    N = ntok(V); lp = N / max(1, sum(sum(p["pstart"]) for p in V))   # VMS mean paragraph length in words
    paras, cur, n = [], [], 0
    for v in BF.verses(BF.RAW / f"{lang}.xml"):
        cur += BF.words(lang, v)
        if len(cur) >= lp: paras.append(cur); n += len(cur); cur = []
        if n >= N + 2000: break
    L, S, n = [], [], 0
    for para in paras:
        for j, l in enumerate(wrap(para)):
            if n >= N: break
            L.append(l); S.append(j == 0); n += len(l)
    return [dict(lines=L[i:i + LPP], pstart=S[i:i + LPP]) for i in range(0, len(L), LPP)]
def verse(name, V):
    import verse_lines as VL
    p = VL.SRC[name]; N = ntok(V); L, n = [], 0
    for l in VL.lines_of(p, N + 2000):
        if n >= N: break
        L.append(l); n += len(l)
    return [dict(lines=L[i:i + LPP]) for i in range(0, len(L), LPP)]
def timm(seed, V):
    import vert_copy_audit as VA
    from timm_port.run import build_props, generate_min_tokens
    N = ntok(V); p = build_props(VA.CONF, seed=seed, source_chooser="page"); L, n = [], 0
    for l in generate_min_tokens(p, N + 2000)[2]:
        if not l.split(): continue
        if n >= N: break
        L.append(l.split()); n += len(L[-1])
    return [dict(lines=L[i:i + LPP]) for i in range(0, len(L), LPP)]
def dice(kind, seed, V):
    import core_syllable as CS
    if kind == "DEdge":   # 2026-11-26 batch 4: fitted chain on word-edge glyphs
        rng = random.Random(seed); prose = [l for p in V for l in p["lines"]]
        d = [CS.dec(w) for l in prose for w in l] + [CS.dec(w) for p in V for w in p["labels"]]; C3 = [collections.Counter(x[j] for x in d) for j in range(3)]
        ks = [list(c) for c in C3]; ws = [[C3[j][k] for k in ks[j]] for j in range(3)]
        FG = collections.Counter(glyphs(w)[0] for l in prose for w in l); fk, fw = list(FG), [FG[k] for k in FG]
        Tr = collections.defaultdict(collections.Counter)
        for l in prose:
            for a, b in zip(l, l[1:]): Tr[glyphs(a)[-1]][glyphs(b)[0]] += 1
        def raw():
            while True:
                w = "".join(rng.choices(ks[j], ws[j])[0] for j in range(3))
                if w: return w
        def word(prev):
            t = Tr.get(glyphs(prev)[-1]) if prev else None
            tgt = rng.choices(list(t), list(t.values()))[0] if (t and rng.random() >= 0.1) else rng.choices(fk, fw)[0]
            for _ in range(200):
                w = raw()
                if glyphs(w)[0] == tgt: return w
            return w
        def line(n):
            row = []
            for _ in range(n): row.append(word(row[-1] if row else None))
            return row
        return [dict(lines=[line(len(l)) for l in p["lines"]], pstart=list(p["pstart"]), labels=line(len(p["labels"])), meta=dict(p["meta"])) for p in V]
    if kind == "Dquire":  # 2026-11-26 batch 4 power check: one table per quire
        out = [None] * len(V)
        for k, lab in enumerate(sorted({p["meta"]["quire"] or "" for p in V})):
            ids = [i for i, p in enumerate(V) if (p["meta"]["quire"] or "") == lab]
            for i, q in zip(ids, dice("D0", seed * 100 + k, [V[i] for i in ids])): out[i] = q
        return out
    if kind == "Ddraw":   # 2026-11-26 batch 4 power check: shorter words in interrupted/narrow lines
        rng = random.Random(seed); base = dice("D0", seed, V); alt = dice("D0", seed + 1000, V); G = line_geom(); out = []
        for p, b, a in zip(V, base, alt):
            g = G.get(p["meta"].get("folio"), []); L = [list(l) for l in b["lines"]]
            if len(g) == len(L):
                spans = [x[2] for x in g if x]; med = np.median(spans) if spans else 0
                for li, x in enumerate(g):
                    if x is not None and ((x[0] >= 2 and x[1] >= 100) or x[2] < 0.6 * med):
                        L[li] = [min(u, v, key=lambda w: len(glyphs(w))) if rng.random() < 0.3 else u for u, v in zip(L[li], a["lines"][li])]
            q = dict(b); q["lines"] = L; out.append(q)
        return out
    if kind in ("DMark", "Grille", "GrilleS", "GrilleL"):   # 2026-11-26 batch 3/4 (see registration deviations)
        rng = random.Random(seed); prose = [l for p in V for l in p["lines"]]
        dec = {w: CS.dec(w) for l in prose for w in l}
        for w in [w for p in V for w in p["labels"]]: dec.setdefault(w, CS.dec(w))
        cores = [dec[w][1] for l in prose for w in l]
        if kind == "DMark":
            pair = lambda w: (dec[w][0], dec[w][2])
            M = collections.Counter(pair(w) for l in prose for w in l); F = collections.Counter(pair(l[0]) for l in prose if l)
            Tr = collections.defaultdict(collections.Counter)
            for l in prose:
                for a, b in zip(l, l[1:]): Tr[pair(a)][pair(b)] += 1
            mk, mw = list(M), np.array([M[k] for k in M], float); mw /= mw.sum(); fk, fw = list(F), [F[k] for k in F]
            def nxt(prev):
                if prev is None: return rng.choices(fk, fw)[0]
                t = Tr.get(prev)
                if not t or rng.random() < 0.1: return mk[rng.choices(range(len(mk)), mw)[0]]
                return rng.choices(list(t), list(t.values()))[0]
            def line(n):
                row, prev = [], None
                for _ in range(n): pr = nxt(prev); row.append(pr[0] + rng.choice(cores) + pr[1]); prev = pr
                return row
        else:
            cols = [[dec[w][j] for l in prose for w in l] for j in range(3)]
            NR, OF = {"Grille": (240, 3), "GrilleS": (60, 1), "GrilleL": (960, 7)}[kind]
            TAB = [[rng.choice(cols[j]) for j in range(3)] for _ in range(NR)]; st = {"ptr": rng.randrange(NR)}
            def word():
                while True:
                    p_ = st["ptr"]; w = "".join(TAB[(p_ + (0 if j == 0 else rng.randint(0, OF))) % NR][j] for j in range(3)); st["ptr"] += rng.randint(1, 3)
                    if w: return w
            def line(n): return [word() for _ in range(n)]
        return [dict(lines=[line(len(l)) for l in p["lines"]], pstart=list(p["pstart"]), labels=line(len(p["labels"])), meta=dict(p["meta"])) for p in V]
    if kind in ("Dreg", "DregA"):   # 2026-12-03 batch 5 (FITTED: persistence DREG_S fitted to W6 alone; locates only)
        rng = random.Random(seed); toks = [w for p in V for l in p["lines"] for w in l] + [w for p in V for w in p["labels"]]
        d = [CS.dec(w) for w in toks]; C3 = [collections.Counter(x[j] for x in d) for j in range(3)]
        def plen(x): n_ = len(glyphs(x)) if x else 0; return min(n_, 2)
        cls_of = {k: plen(k) for k in C3[0]}; byc = collections.defaultdict(list)
        for k in C3[0]: byc[cls_of[k]].append(k)
        cw = collections.Counter(); [cw.__setitem__(cls_of[k], cw[cls_of[k]] + C3[0][k]) for k in C3[0]]
        ck = sorted(cw); cwt = [cw[c] for c in ck]; ks = [list(C3[j]) for j in (1, 2)]; ws = [[C3[j][k] for k in ks[j - 1]] for j in (1, 2)]
        s_ = DREG_S if DREG_S is not None else 0.0
        def line(n):
            row, st, h = [], None, [None, None]
            for _ in range(n):
                st = st if (st is not None and rng.random() < s_) else rng.choices(ck, cwt)[0]
                pool = byc[st]; w = [C3[0][k] for k in pool]
                if kind == "DregA" and h[-1] is not None:
                    w = [x * (0.8 if k == h[-1] else 1.1 if (k == h[-2] and h[-2] != h[-1]) else 1.0) for k, x in zip(pool, w)]
                pre = rng.choices(pool, w)[0]; h.append(pre)
                wd = pre + rng.choices(ks[0], ws[0])[0] + rng.choices(ks[1], ws[1])[0]
                row.append(wd or rng.choices(ks[0], ws[0])[0] or "o")
            return row
        return [dict(lines=[line(len(l)) for l in p["lines"]], pstart=list(p["pstart"]), labels=line(len(p["labels"])), meta=dict(p["meta"])) for p in V]
    if kind == "Dsec":    # 2026-11-26 power check: one table per section
        out = [None] * len(V)
        for k, lab in enumerate(sorted({p["meta"]["sec"] or "" for p in V})):
            ids = [i for i, p in enumerate(V) if (p["meta"]["sec"] or "") == lab]
            for i, q in zip(ids, dice("D0", seed * 100 + k, [V[i] for i in ids])): out[i] = q
        return out
    if kind == "D2tab":   # 2026-11-26 batch 2: two tables, one per Currier language (pooled for pages with neither)
        out = [None] * len(V)
        for lab in ("A", "B", None):
            ids = [i for i, p in enumerate(V) if (p["meta"]["lang"] if p["meta"]["lang"] in ("A", "B") else None) == lab]
            if not ids: continue
            src = [V[i] for i in ids] if lab else V
            sub = dice("D0", seed * 10 + ("AB".index(lab) if lab else 2), src)
            for i, q in zip(ids, sub if lab else [sub[i] for i in ids]): out[i] = q
        return out
    rng = random.Random(seed); toks = [w for p in V for l in p["lines"] for w in l] + [w for p in V for w in p["labels"]]
    d = [CS.dec(w) for w in toks]; C = [collections.Counter(x[j] for x in d) for j in range(3)]; keys = [list(c) for c in C]
    base = [np.array([C[j][k] for k in keys[j]], float) for j in range(3)]; walk = [np.zeros(len(keys[j])) for j in range(3)]
    def draw(j, prev, prev2):
        w = base[j] * np.exp(walk[j]) if kind == "Ddrift" else base[j].copy()
        if j != 1 and prev is not None and kind in ("Davoid", "Dpersev"):
            ip = keys[j].index(prev)
            if kind == "Davoid":
                w[ip] *= 0.8
                if prev2 is not None and prev2 != prev: w[keys[j].index(prev2)] *= 1.1
            else: w[ip] *= 1.25
        return rng.choices(keys[j], w)[0]
    out = []
    for p in V:
        if kind == "Ddrift":
            for j in range(3): walk[j] += np.array([rng.gauss(0, 0.1) for _ in keys[j]])
        def line(n):
            hist = [[None, None], [None, None], [None, None]]; row = []
            for _ in range(n):
                parts = []
                for j in range(3): x = draw(j, hist[j][-1], hist[j][-2]); hist[j].append(x); parts.append(x)
                row.append("".join(parts))
            return row
        out.append(dict(lines=[line(len(l)) for l in p["lines"]], pstart=list(p["pstart"]), labels=line(len(p["labels"])), meta=dict(p["meta"])))
    return out
def build_texts():
    V = vms_pages(); T = {"VMS": V}
    for s in SEEDS:
        for k in DICE: T[f"{k}:{s}"] = dice(k, s, V)
        T[f"Timm:{s}"] = stretch_meta(timm(s, V), V)
    for n in NATS: T[f"Bible:{n}"] = stretch_meta(bible(n, V), V)
    import verse_lines as VL
    for n in VL.SRC: T[f"Verse:{n}"] = stretch_meta(verse(n, V), V)
    pickle.dump(T, open(CACHE, "wb")); return T
def cls(name): return name.split(":")[0] if ":" in name else name

# ---------------------------------------------------------------- nulls (pages -> new pages)
def cp(p, lines): q = dict(p); q["lines"] = lines; return q
def refill(words, shape): it = iter(words); return [[next(it) for _ in range(n)] for n in shape]
def n_line(P, rng): return [cp(p, [rng.sample(l, len(l)) for l in p["lines"]]) for p in P]
def n_page(P, rng):
    out = []
    for p in P:
        w = [x for l in p["lines"] for x in l]; rng.shuffle(w); out.append(cp(p, refill(w, [len(l) for l in p["lines"]])))
    return out
def n_section(P, rng):
    g = collections.defaultdict(list)
    for i, p in enumerate(P): g[(p["meta"]["sec"], p["meta"]["lang"])].append(i)
    out = list(P)
    for ids in g.values():
        w = [x for i in ids for l in P[i]["lines"] for x in l]; rng.shuffle(w); it = iter(w)
        for i in ids: out[i] = cp(P[i], [[next(it) for _ in l] for l in P[i]["lines"]])
    return out
def n_lineorder(P, rng):
    out = []
    for p in P: o = rng.sample(range(len(p["lines"])), len(p["lines"])); out.append(cp(p, [p["lines"][i] for i in o]))
    return out
def n_glyph(P, rng): return [cp(p, [["".join(x) for x in (rng.sample(g, len(g)) for g in map(glyphs, l))] for l in p["lines"]]) for p in P]
def n_labelprose(P, rng):
    out = []
    for p in P:
        w = [x for l in p["lines"] for x in l] + list(p["labels"]); rng.shuffle(w); nl = len(p["labels"])
        q = cp(p, refill(w[nl:], [len(l) for l in p["lines"]])); q["labels"] = w[:nl]; out.append(q)
    return out
NULLS = dict(line=n_line, page=n_page, section=n_section, lineorder=n_lineorder, glyph=n_glyph, labelprose=n_labelprose)

# ---------------------------------------------------------------- helpers
_G = {}
EVA = [True]   # 2026-11-26 deviation: EVA units only for VMS/Takahashi/Timm/dice texts; letters for Bible and verse
def set_text_class(name):
    e = cls(name) in ("VMS", "Takahashi", "Timm") or cls(name).startswith(("D", "Grille"))
    if e != EVA[0]: EVA[0] = e; _G.clear()
def glyphs(w):
    g = _G.get(w)
    if g is None and not EVA[0]: g = _G[w] = tuple(w)
    if g is None:
        import core_syllable as CS
        g, i = [], 0
        while i < len(w):
            u = next((u for u in CS.UNITS if w.startswith(u, i)), w[i]) if w.isascii() else w[i]; g.append(u); i += len(u)
        _G[w] = g = tuple(g)
    return g
def pmi_terms(P, pairs_of):
    """pairs_of(page) -> list of (a, b). Per page: (sum of PMI over its pairs, n pairs), PMI from the whole text (MI estimate)."""
    per = [pairs_of(p) for p in P]; J = collections.Counter(x for ps in per for x in ps); A = collections.Counter(); B = collections.Counter()
    for (a, b), c in J.items(): A[a] += c; B[b] += c
    n = sum(J.values()) or 1
    def pmi(a, b): return math.log2(J[(a, b)] * n / (A[a] * B[b]))
    return np.array([[sum(pmi(a, b) for a, b in ps), len(ps)] for ps in per], float)
def ratio_terms(f): return lambda P: np.array([f(p) for p in P], float)
def cos(a, b):
    num = sum(v * b.get(k, 0) for k, v in a.items()); return num / math.sqrt(sum(v * v for v in a.values()) * sum(v * v for v in b.values()) or 1)
def bags(P): return [collections.Counter(w for l in p["lines"] for w in l) for p in P]
def runs_offset(P, key):
    """Contiguous-block labels shifted by half the median block length (both directions) -> two fake label sequences."""
    lab = [p["meta"].get(key) for p in P]; runs, cur = [], 1
    for a, b in zip(lab, lab[1:]):
        if a == b: cur += 1
        else: runs.append(cur); cur = 1
    runs.append(cur); h = max(1, int(np.median(runs)) // 2); n = len(lab)
    return [[lab[min(n - 1, max(0, i + s))] for i in range(n)] for s in (h, -h)]

# ---------------------------------------------------------------- rows
# need: features a text class must have. 'linebreak' = statistic depends on where lines break (Bible n/a); 'para'; 'labels'.
ROWS = []
def row(id, level, desc, null, need=()):
    def deco(f): ROWS.append(dict(id=id, level=level, desc=desc, null=null, need=set(need), f=f)); return f
    return deco

@row("G1", "glyph", "glyph bigram predictability inside words (sum of PMI of adjacent glyphs, bits per glyph pair)", "glyph")
def g1(P): return pmi_terms(P, lambda p: [x for l in p["lines"] for w in l for x in zip(("^",) + glyphs(w), glyphs(w) + ("$",))])
@row("G2", "position in word", "glyph identity vs position in word (first/middle/last), MI bits", "glyph")
def g2(P): return pmi_terms(P, lambda p: [(g, "F" if i == 0 else "L" if i == len(gs) - 1 else "M") for l in p["lines"] for w in l for gs in [glyphs(w)] for i, g in enumerate(gs)])
@row("W1", "word", "exact repeat of the previous word in the line (rate)", "line")
def w1(P): return ratio_terms(lambda p: (sum(a == b for l in p["lines"] for a, b in zip(l, l[1:])), sum(max(0, len(l) - 1) for l in p["lines"])))(P)
@row("W2", "word", "previous word in the line differs by one glyph (rate)", "line")
def w2(P):
    def d1(a, b):
        a, b = glyphs(a), glyphs(b)
        if a == b or abs(len(a) - len(b)) > 1: return False
        if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
        s, t = (a, b) if len(a) < len(b) else (b, a); return any(t[:i] + t[i + 1:] == s for i in range(len(t)))
    return ratio_terms(lambda p: (sum(d1(a, b) for l in p["lines"] for a, b in zip(l, l[1:])), sum(max(0, len(l) - 1) for l in p["lines"])))(P)
@row("W3", "word", "last glyph of a word vs first glyph of the next word in the line, MI bits", "line")
def w3(P): return pmi_terms(P, lambda p: [(glyphs(a)[-1], glyphs(b)[0]) for l in p["lines"] for a, b in zip(l, l[1:])])
@row("W4", "word", "lag-1 covariance of word length (glyphs) within lines, in units of the text's length variance", "line")
def w4(P):
    L = [len(glyphs(w)) for p in P for l in p["lines"] for w in l]; mu, var = np.mean(L), np.var(L) or 1
    return ratio_terms(lambda p: (sum((len(glyphs(a)) - mu) * (len(glyphs(b)) - mu) / var for l in p["lines"] for a, b in zip(l, l[1:])), sum(max(0, len(l) - 1) for l in p["lines"])))(P)
@row("W5", "word", "same word type twice in a line (any distance >= 2), rate per word pair at distance >= 2", "page")
def w5(P): return ratio_terms(lambda p: (sum(l[i] == l[j] for l in p["lines"] for i in range(len(l)) for j in range(i + 2, len(l))), sum(max(0, (len(l) - 1) * (len(l) - 2) // 2) for l in p["lines"])))(P)
def posclass(l, i): return "I" if i == 0 else "E" if i == len(l) - 1 else "M"
@row("L1", "line start", "first glyph of a word vs its line position (initial/medial/final), MI bits", "line", ["linebreak"])
def l1(P): return pmi_terms(P, lambda p: [(glyphs(w)[0], posclass(l, i)) for l in p["lines"] if len(l) >= 3 for i, w in enumerate(l)])
@row("L2", "line end", "last glyph of a word vs its line position (initial/medial/final), MI bits", "line", ["linebreak"])
def l2(P): return pmi_terms(P, lambda p: [(glyphs(w)[-1], posclass(l, i)) for l in p["lines"] if len(l) >= 3 for i, w in enumerate(l)])
@row("L3", "line start", "length (glyphs) of the line's first word minus the line's mean word length", "line", ["linebreak"])
def l3(P): return ratio_terms(lambda p: (sum(len(glyphs(l[0])) - np.mean([len(glyphs(w)) for w in l]) for l in p["lines"] if len(l) >= 3), sum(len(l) >= 3 for l in p["lines"])))(P)
@row("L4", "line end", "length (glyphs) of the line's last word minus the line's mean word length", "line", ["linebreak"])
def l4(P): return ratio_terms(lambda p: (sum(len(glyphs(l[-1])) - np.mean([len(glyphs(w)) for w in l]) for l in p["lines"] if len(l) >= 3), sum(len(l) >= 3 for l in p["lines"])))(P)
@row("L5", "line length", "covariance of a line's word count with its mean word length (fitting words to space), z-units of the text", "page", ["linebreak"])
def l5(P):
    ls = [l for p in P for l in p["lines"]]; n = np.array([len(l) for l in ls]); m = np.array([np.mean([len(glyphs(w)) for w in l]) for l in ls])
    mn, sn, mm, sm = n.mean(), n.std() or 1, m.mean(), m.std() or 1
    return ratio_terms(lambda p: (sum((len(l) - mn) / sn * (np.mean([len(glyphs(w)) for w in l]) - mm) / sm for l in p["lines"]), len(p["lines"])))(P)
@row("L6", "line (cross-line)", "last glyph of a line vs first glyph of the next line, MI bits", "lineorder", ["linebreak"])
def l6(P): return pmi_terms(P, lambda p: [(glyphs(a[-1])[-1], glyphs(b[0])[0]) for a, b in zip(p["lines"], p["lines"][1:])])
@row("P1", "paragraph", "first glyph of a word vs whether its line is a paragraph's first line, MI bits", "page", ["para"])
def p1(P): return pmi_terms(P, lambda p: [(glyphs(w)[0], s) for l, s in zip(p["lines"], p["pstart"]) for w in l])
@row("P2", "paragraph", "first glyph of a word vs whether it is a paragraph's first word, MI bits", "page", ["para"])
def p2(P): return pmi_terms(P, lambda p: [(glyphs(w)[0], s and i == 0) for l, s in zip(p["lines"], p["pstart"]) for i, w in enumerate(l)])
@row("Pg1", "page", "a token's type occurs elsewhere on the same page (rate); null keeps page sizes, mixes pages of the same section+language", "section")
def pg1(P):
    def f(p):
        c = collections.Counter(w for l in p["lines"] for w in l); return (sum(v for v in c.values() if v > 1), sum(c.values()))
    return ratio_terms(f)(P)

# pairwise rows: return per-page [obs_num, obs_den, null_num, null_den] directly (no transformation null)
def prow(id, level, desc, null, need=()):
    def deco(f): ROWS.append(dict(id=id, level=level, desc=desc, null=null, need=set(need), f=f, pair=True)); return f
    return deco
@prow("Pg2", "page", "word-count cosine of consecutive pages minus that of random non-adjacent pages of the same section+language", "random partner page, same section+language")
def pg2(P, rng):
    B = bags(P); g = collections.defaultdict(list)
    for i, p in enumerate(P): g[(p["meta"]["sec"], p["meta"]["lang"])].append(i)
    T = []
    for i in range(len(P) - 1):
        key = (P[i]["meta"]["sec"], P[i]["meta"]["lang"])
        if (P[i + 1]["meta"]["sec"], P[i + 1]["meta"]["lang"]) != key: T.append([0, 0, 0, 0]); continue
        c = [j for j in g[key] if abs(j - i) > 1]
        if not c: T.append([0, 0, 0, 0]); continue
        T.append([cos(B[i], B[i + 1]), 1, np.mean([cos(B[i], B[rng.choice(c)]) for _ in range(K)]), 1])
    T.append([0, 0, 0, 0]); return np.array(T, float)
def block_row(key):
    def f(P, rng):
        B = bags(P); lab = [p["meta"].get(key) for p in P]; fake = runs_offset(P, key); T = []
        for i in range(len(P)):
            def mean_sim(L):
                c = [j for j in range(len(P)) if j != i and abs(j - i) > 1 and L[j] == L[i] and P[j]["meta"]["sec"] == P[i]["meta"]["sec"]]
                return np.mean([cos(B[i], B[j]) for j in c]) if c else None
            o = mean_sim(lab); nl = [x for x in (mean_sim(F) for F in fake) if x is not None]
            T.append([o, 1, np.mean(nl), 1] if o is not None and nl else [0, 0, 0, 0])
        return np.array(T, float)
    return f
for key, lv in (("quire", "quire"), ("hand", "hand"), ("lang", "Currier language")):
    ROWS.append(dict(id=f"B-{key}", level=lv, desc=f"mean word-count cosine with same-{key} pages of the same section (excluding the page and its neighbours), minus the same with {key} boundaries shifted by half a median block",
                     null="shifted boundary", need=set(), f=block_row(key), pair=True))
@prow("F1", "folio side", "cosine of facing pages (verso with next recto) minus cosine of the two sides of one leaf (recto with its own verso)", "same-leaf pair")
def f1(P, rng):
    B = bags(P); T = []
    for i in range(len(P)):
        if P[i]["meta"]["side"] == "v" and 0 < i < len(P) - 1 and P[i - 1]["meta"]["side"] == "r" and P[i + 1]["meta"]["side"] == "r":
            T.append([cos(B[i], B[i + 1]), 1, cos(B[i - 1], B[i]), 1])
        else: T.append([0, 0, 0, 0])
    return np.array(T, float)
@prow("Lb1", "labels vs prose", "label words that occur in the prose of the same page minus a random other page of the same section (rate per label)", "random page, same section", ["labels"])
def lb1(P, rng):
    S = [set(w for l in p["lines"] for w in l) for p in P]; g = collections.defaultdict(list)
    for i, p in enumerate(P): g[p["meta"]["sec"]].append(i)
    T = []
    for i, p in enumerate(P):
        c = [j for j in g[p["meta"]["sec"]] if j != i]
        if not p["labels"] or not c: T.append([0, 0, 0, 0]); continue
        T.append([sum(w in S[i] for w in p["labels"]), len(p["labels"]), np.mean([sum(w in S[rng.choice(c)] for w in p["labels"]) for _ in range(K)]), len(p["labels"])])
    return np.array(T, float)
@row("Lb2", "labels vs prose", "mean length (glyphs) of label words minus prose words on the same page", "labelprose", ["labels"])
def lb2(P):
    def f(p):
        if not p["labels"]: return (0, 0)
        pr = [len(glyphs(w)) for l in p["lines"] for w in l]; return ((np.mean([len(glyphs(w)) for w in p["labels"]]) - np.mean(pr)) * len(p["labels"]), len(p["labels"]))
    return ratio_terms(f)(P)
# ---- added 2026-11-26 after the first VMS run (post hoc; not blind -- see NOTES)
for key, lv in (("hand", "hand"), ("lang", "Currier language")):
    ROWS.append(dict(id=f"B-{key}2", level=lv, desc=f"as B-{key}, but its self-test shuffles pages within section only (B-{key}'s self-test kept the {key} grouping, so it was no null). NOT BLIND: B-{key}'s invalid self-test already showed the VMS block effect",
                     null="shifted boundary", need=set(), f=block_row(key), pair=True, selfgroup=("sec",)))
@prow("F2", "folio side", "F1 restricted to facing pairs in the same quire+language+section whose leaf pairs share language+section (post hoc, after F1 was found to be mostly boundary changes)", "same-leaf pair")
def f2(P, rng):
    B = bags(P); T = []
    for i in range(len(P)):
        if P[i]["meta"]["side"] == "v" and 0 < i < len(P) - 1 and P[i - 1]["meta"]["side"] == "r" and P[i + 1]["meta"]["side"] == "r":
            a, b, c = P[i - 1]["meta"], P[i]["meta"], P[i + 1]["meta"]
            if all(b[k] == c[k] for k in ("quire", "lang", "sec")) and all(a[k] == b[k] for k in ("lang", "sec")):
                T.append([cos(B[i], B[i + 1]), 1, cos(B[i - 1], B[i]), 1]); continue
        T.append([0, 0, 0, 0])
    return np.array(T, float)
# ---- added 2026-11-26 (advisor): block rows with the registered recompute bootstrap. Per-page block terms reuse many pages,
# so resampling them understated the SE (null z RMS 1.2-2.5). Here each bootstrap replicate resamples pages and recomputes the
# statistic on the resample (a page is never paired with its own duplicate). Quire's VMS value was never seen; hand/lang are not blind.
def block_direct(key):
    def f(P, rng):
        import zlib
        B = bags(P); n = len(P); M = np.array([[cos(B[i], B[j]) for j in range(n)] for i in range(n)])
        lab = [p["meta"].get(key) for p in P]; fake = runs_offset(P, key); sec = [p["meta"]["sec"] for p in P]
        def stat(idx):
            idx = np.asarray(idx); E = []
            for L in [lab] + fake:
                num = den = 0.0
                for a in idx:
                    js = [b for b in idx if b != a and abs(b - a) > 1 and L[b] == L[a] and sec[b] == sec[a]]
                    if js: num += M[a, js].mean(); den += 1
                E.append(num / den if den else np.nan)
            return E[0] - np.nanmean(E[1:])
        e = stat(range(n)); g = np.random.default_rng(zlib.crc32(key.encode()))
        bs = np.array([stat(g.integers(0, n, n)) for _ in range(NB)]); bs = bs[np.isfinite(bs)]; se = float(bs.std(ddof=1))
        return dict(E=float(e), se=se, z=float(e / se) if se > 0 else 0.0, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    return f
for key, lv in (("quire", "quire"), ("hand", "hand"), ("lang", "Currier language")):
    ROWS.append(dict(id=f"B-{key}3", level=lv, desc=f"as B-{key}, with the registered recompute bootstrap and a section-only self-test" + ("" if key == "quire" else f" (NOT BLIND: B-{key}'s invalid self-test showed the VMS effect)"),
                     null="shifted boundary", need=set(), f=None, direct=block_direct(key), selfgroup=("sec",)))
# ---- batch 2 (2026-11-26; registered deviation "batch 2" written before these were run)
def block_direct2(key, cond):
    """Like block_direct, but conditioned on `cond` meta keys instead of section (for the section row itself)."""
    def f(P, rng):
        import zlib
        B = bags(P); n = len(P); M = np.array([[cos(B[i], B[j]) for j in range(n)] for i in range(n)])
        lab = [p["meta"].get(key) for p in P]; fake = runs_offset(P, key); cnd = [tuple(p["meta"].get(k) for k in cond) for p in P]
        def stat(idx):
            idx = np.asarray(idx); E = []
            for L in [lab] + fake:
                num = den = 0.0
                for a in idx:
                    js = [b for b in idx if b != a and abs(b - a) > 1 and L[b] == L[a] and cnd[b] == cnd[a]]
                    if js: num += M[a, js].mean(); den += 1
                E.append(num / den if den else np.nan)
            return E[0] - np.nanmean(E[1:])
        e = stat(range(n)); g = np.random.default_rng(zlib.crc32((key + "|" + ",".join(cond)).encode()))
        bs = np.array([stat(g.integers(0, n, n)) for _ in range(NB)]); bs = bs[np.isfinite(bs)]; se = float(bs.std(ddof=1))
        return dict(E=float(e), se=se, z=float(e / se) if se > 0 else 0.0, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    return f
ROWS.append(dict(id="S1", level="section", desc="mean word-count cosine with same-section pages of the same Currier language (excluding the page and its neighbours), minus the same with section boundaries shifted by half a median block",
                 null="shifted boundary", need=set(), f=None, direct=block_direct2("sec", ("lang",)), selfgroup=("lang",)))
def n_linefirst(P, rng):
    out = []
    for p in P:
        L = [list(l) for l in p["lines"]]; f = [l[0] for l in L if l]; rng.shuffle(f); it = iter(f)
        for l in L:
            if l: l[0] = next(it)
        out.append(cp(p, L))
    return out
NULLS["linefirst"] = n_linefirst
@row("P3", "paragraph", "among line-first words only: first glyph vs whether the line is a paragraph's first line, MI bits (separates P2 from the line-start effect L1)", "linefirst", ["para"])
def p3(P): return pmi_terms(P, lambda p: [(glyphs(l[0])[0], s) for l, s in zip(p["lines"], p["pstart"]) if l])
_LB = {}
def line_geom():
    """{folio: [(n_fragments, max_gap_px, span_px) per P line in ZL order]} from site/data/boxes.json; None where a line has no box."""
    if _LB: return _LB
    import byear_curB2 as B
    bx = collections.defaultdict(list)
    for v in json.load(open(R / "site/data/boxes.json")).values():
        for f, loc, x0, y0, x1, y1 in v: bx[(f, str(loc))].append((x0, x1))
    for f in B.ZL:
        out = []
        for l in f.loci:
            if l.locus_type != "P" or not l.words: continue
            fr = sorted(bx.get((f.folio_id, str(l.line_id)), []))
            if not fr: out.append(None); continue
            gap = max([b[0] - a[1] for a, b in zip(fr, fr[1:])] or [0]); out.append((len(fr), gap, fr[-1][1] - fr[0][0]))
        _LB[f.folio_id] = out
    return _LB
def geom_row(kind):
    def f(P):
        G = line_geom(); T = []
        for p in P:
            g = G.get(p["meta"].get("folio"), [])
            if len(g) != len(p["lines"]): T.append((0, 0)); continue
            spans = [x[2] for x in g if x]; med = np.median(spans) if spans else 0
            mark = [x is not None and ((x[0] >= 2 and x[1] >= 100) if kind == "gap" else (x[2] < 0.6 * med)) for x in g]
            allw = [len(glyphs(w)) for l in p["lines"] for w in l]
            if not allw or not any(mark): T.append((0, 0)); continue
            mu = np.mean(allw); sel = [len(glyphs(w)) - mu for l, m in zip(p["lines"], mark) if m for w in l]
            T.append((sum(sel), len(sel)))
        return np.array(T, float)
    return f
ROWS.append(dict(id="D1", level="drawing layout", desc="mean word length (glyphs) in lines interrupted by a drawing (OCR fragments with a gap >= 100 px), minus the page mean",
                 null="page", need={"boxes"}, f=geom_row("gap")))
ROWS.append(dict(id="D2", level="drawing layout", desc="mean word length (glyphs) in narrow lines (span < 60% of the page's median, text squeezed beside a drawing), minus the page mean",
                 null="page", need={"boxes"}, f=geom_row("narrow")))
# ---- batch 4 (2026-11-26): part-length covariance rows
def part_row(j):
    def f(P):
        import core_syllable as CS
        L = [len(glyphs(CS.dec(w)[j])) if CS.dec(w)[j] else 0 for p in P for l in p["lines"] for w in l]; mu, var = np.mean(L), np.var(L) or 1
        def ln(w): x = CS.dec(w)[j]; return len(glyphs(x)) if x else 0
        return ratio_terms(lambda p: (sum((ln(a) - mu) * (ln(b) - mu) / var for l in p["lines"] for a, b in zip(l, l[1:])), sum(max(0, len(l) - 1) for l in p["lines"])))(P)
    return f
for j, (rid, nm) in enumerate((("W6", "prefix"), ("W7", "core"), ("W8", "suffix"))):
    ROWS.append(dict(id=rid, level="word", desc=f"lag-1 covariance of {nm} length (glyphs; 0 if empty; core_syllable.dec split) within lines, in units of its variance", null="line", need={"vmsparts"}, f=part_row(j)))
# 2026-12-03 batch 5: previous word -> continuation of this word beyond its first glyph (letter/EVA glyphs, no affix lists).
# Pairs ((first glyph, previous word bucket), rest-of-word bucket); buckets = the text's top 30 word types / top 60 rests, else '.'.
# Within-line null keeps the first-glyph/rest link, so E ~ I(prev; rest | first glyph). GROSS effect: CP5 already names much of it.
def w9_pairs(P, skip_same):
    W = collections.Counter(w for p in P for l in p["lines"] for w in l); topw = {w for w, _ in W.most_common(30)}
    RR = collections.Counter("".join(glyphs(w)[1:]) for p in P for l in p["lines"] for w in l); topr = {r for r, _ in RR.most_common(60)}
    def pairs(p):
        out = []
        for l in p["lines"]:
            for a, b in zip(l, l[1:]):
                if skip_same and a == b: continue
                g = glyphs(b); r = "".join(g[1:]); out.append(((g[0], a if a in topw else "."), r if r in topr else "."))
        return out
    return pmi_terms(P, pairs)
ROWS.append(dict(id="W9", level="word", desc="previous word (top-30 types) predicts the rest of this word given its first glyph: I(prev; rest | first glyph), bits per pair (gross; adjacent pairs within lines)", null="line", need=set(), f=lambda P: w9_pairs(P, False)))
ROWS.append(dict(id="W9b", level="word", desc="as W9, excluding identical neighbours (so it is not W1 again)", null="line", need=set(), f=lambda P: w9_pairs(P, True)))
SUPERSEDED = {"B-quire": "B-quire3 (understated SE)", "B-hand2": "B-hand3 (understated SE)", "B-lang2": "B-lang3 (understated SE)", "F1": "F2 (post hoc): F1 is mostly language/section/quire changes between leaves", "B-hand": "B-hand2 (invalid self-test)", "B-lang": "B-lang2 (invalid self-test)"}

# ---------------------------------------------------------------- engine
def has(name, need):
    c = cls(name)
    if "linebreak" in need and c == "Bible": return False
    if "para" in need and c in ("Verse", "Timm"): return False
    if "vmsparts" in need and c in ("Bible", "Verse"): return False   # 2026-11-26 deviation after batch 4
    if "labels" in need and c not in ("VMS", "Takahashi") and not c.startswith(("D", "Grille")): return False
    if "boxes" in need and c != "VMS" and not c.startswith(("D", "Grille")): return False
    return True
def terms(r, P, rng, k=K):
    if r.get("direct"): raise ValueError("direct rows summarise themselves")
    if r.get("pair"): return r["f"](P, rng)
    o = r["f"](P); nul = np.mean([r["f"](NULLS[r["null"]](P, rng)) for _ in range(k)], axis=0)
    return np.hstack([o, nul])
def est(T): return T[:, 0].sum() / max(T[:, 1].sum(), 1e-12) - T[:, 2].sum() / max(T[:, 3].sum(), 1e-12)
def summarise(T, seed=0):
    rng = np.random.default_rng(seed); E = est(T); bs = np.array([est(T[rng.integers(0, len(T), len(T))]) for _ in range(NB)])
    se = float(bs.std(ddof=1)); return dict(E=float(E), se=se, z=float(E / se) if se > 0 else 0.0, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
def selftest(r, P, rng):
    """One null draw scored as if it were the text (pair rows: the text with pages shuffled within section+language)."""
    if r.get("pair") or r.get("direct"):
        g = collections.defaultdict(list); keys = r.get("selfgroup", ("sec", "lang"))
        for i, p in enumerate(P): g[tuple(p["meta"][k] for k in keys)].append(i)
        Q = list(P)
        for ids in g.values():
            sh = rng.sample(ids, len(ids))
            for a, b in zip(ids, sh): Q[a] = dict(P[b], meta=P[a]["meta"])
        return r["direct"](Q, rng) if r.get("direct") else summarise(r["f"](Q, rng))
    return summarise(terms(r, NULLS[r["null"]](P, rng), rng, KS))
_T = None
def job(a):
    global _T
    name, ids, do_self, src = a
    if src: P = vms_pages(src)
    else:
        if _T is None: _T = pickle.load(open(CACHE, "rb"))
        P = _T[name]
    out = {}; set_text_class(name)
    for r in ROWS:
        if r["id"] not in ids or not has(name, r["need"]): continue
        import zlib   # 2026-11-26: was hash((id, name)), which varies per process; runs before this change are not bit-reproducible
        rng = random.Random(zlib.crc32(f"{r['id']}|{name}".encode() + (b"" if not do_self.startswith("retest") else f"|retest {do_self[6:]}".encode()))); t0 = time.time()
        if do_self == "self" or do_self.startswith("retest"): out[r["id"]] = dict(self=selftest(r, P, rng))
        elif r.get("direct"): out[r["id"]] = r["direct"](P, rng)
        else: out[r["id"]] = summarise(terms(r, P, rng))
        out[r["id"]]["sec"] = round(time.time() - t0, 1)
    return name, do_self, out
def commit(): return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=R, capture_output=True, text=True).stdout.strip()
def shares(res, r, c, sign):
    xs = [v[r] for k, v in res["cells"].items() if cls(k) == c and r in v]
    if not xs: return None
    k = sum(np.sign(x["E"]) == sign and abs(x["z"]) >= 2 for x in xs)
    return dict(n=len(xs), k=int(k), shares=bool(k >= math.ceil(len(xs) / 2)), lo=min(x["E"] for x in xs), hi=max(x["E"] for x in xs))
def verdicts(res):
    for r in ROWS:
        rid = r["id"]; v = res["cells"].get("VMS", {}).get(rid)
        def still(k):   # retest rule (deviation, batch 2): broken only if >= 2 of 3 retests also fail
            rt = res.get("retest", {}).get(k, {}).get(rid)
            return rt is None or len(rt) < 3 or sum(abs(z) >= 3 for z in rt) >= 2
        broken = [k for k, x in res["self"].items() if rid in x and abs(x[rid]["self"]["z"]) >= 3 and still(k)]
        d = dict(level=r["level"], desc=r["desc"], null=r["null"], broken=broken, superseded=SUPERSEDED.get(rid))
        if v and not broken:
            sign = np.sign(v["E"]); d["VMS"] = v; d["shows"] = abs(v["z"]) >= 3
            d["cmp"] = {c: (None if ("vmsparts" in r["need"] and c in ("Bible", "Verse")) else shares(res, rid, c, sign)) for c in ("Bible", "Verse", "Timm", "D0", "Davoid", "Dpersev", "Ddrift", "D2tab", "DMark", "Grille", "GrilleS", "GrilleL", "DEdge", "Dsec", "Dquire", "Ddraw", "Dreg", "DregA")}
            imp = [d["cmp"][c] for c in ("Timm", "Davoid", "Dpersev", "Ddrift", "D2tab", "Grille", "GrilleS", "GrilleL") if d["cmp"][c]]   # unfitted only (batch-4 deviation)
            d["candidate"] = bool(d["shows"] and imp and not any(x["shares"] for x in imp) and all(not (x["lo"] <= v["E"] <= x["hi"]) for x in imp))
        res["rows"][rid] = d
if __name__ == "__main__":
    mode = sys.argv[1]; res = json.load(open(OUT)) if OUT.exists() else {}
    res.setdefault("cells", {}); res.setdefault("self", {}); res.setdefault("rows", {}); res.setdefault("log", [])
    if mode == "texts":
        T = build_texts(); print({k: (len(v), ntok(v)) for k, v in T.items()}); sys.exit()
    if mode == "addtexts":   # batch 2: append the two-table dice to the cache without rebuilding the rest
        T = pickle.load(open(CACHE, "rb"))
        for s_ in SEEDS:
            if f"D2tab:{s_}" not in T: T[f"D2tab:{s_}"] = dice("D2tab", s_, T["VMS"])
            if f"Dsec:{s_}" not in T: T[f"Dsec:{s_}"] = dice("Dsec", s_, T["VMS"])
            if DREG_S is not None:
                for k_ in ("Dreg", "DregA"):
                    if f"{k_}:{s_}" not in T: T[f"{k_}:{s_}"] = dice(k_, s_, T["VMS"])
            for k_ in ("DMark", "Grille", "GrilleS", "GrilleL", "DEdge", "Dquire", "Ddraw"):
                if f"{k_}:{s_}" not in T: T[f"{k_}:{s_}"] = dice(k_, s_, T["VMS"])
        pickle.dump(T, open(CACHE, "wb")); print({k: (len(v), ntok(v)) for k, v in T.items() if k.startswith(("D2tab", "Dsec"))}); sys.exit()
    T = pickle.load(open(CACHE, "rb")); ids = set(sys.argv[2:]) or {r["id"] for r in ROWS}
    POWERROWS = {"Dsec": {"S1"}, "Dquire": {"B-quire3"}, "Ddraw": {"D1", "D2"}}   # planted positives run only the rows they check
    def todo(n, done): return (ids & POWERROWS[cls(n)] if cls(n) in POWERROWS else ids) - set(done)
    if mode == "controls":
        jobs = [(n, todo(n, res["cells"].get(n, {})), "obs", None) for n in T if n != "VMS"] + [(n, todo(n, res["self"].get(n, {})), "self", None) for n in T]
    elif mode == "vms":
        jobs = [("VMS", ids - set(res["cells"].get("VMS", {})), "obs", None)]
    elif mode == "takahashi":
        jobs = [("Takahashi", ids, "obs", "VT")]
    elif mode == "naturals_v2":   # 2026-11-26 deviation: recompute Bible/verse cells with letter glyphs; keep the old ones
        for key in ("cells", "self"):
            old = res.setdefault(key + "_v1", {})
            for n in list(res[key]):
                if cls(n) in ("Bible", "Verse") and n not in old: old[n] = res[key].pop(n)
        nat = [n for n in T if cls(n) in ("Bible", "Verse")]
        jobs = [(n, ids, "obs", None) for n in nat] + [(n, ids, "self", None) for n in nat]
    elif mode == "retest":   # every (row, text) self-test at |z| >= 3, three fresh draws each
        fails = [(n, rid) for n, x in res["self"].items() for rid, v in x.items() if rid in ids and abs(v["self"]["z"]) >= 3
                 and len(res.get("retest", {}).get(n, {}).get(rid, [])) < 3]
        jobs = [(n, {rid}, f"retest{k}", None) for n, rid in fails for k in range(3)]
    jobs = [j for j in jobs if j[1]]; res["log"].append(dict(mode=mode, commit=commit(), rows=sorted(ids), t=time.strftime("%F %T")))
    with ProcessPoolExecutor(2) as ex:
        for name, kind, out in ex.map(job, jobs):
            if kind.startswith("retest"):
                for k, v in out.items(): res.setdefault("retest", {}).setdefault(name, {}).setdefault(k, []).append(v["self"]["z"])
            else: res["self" if kind == "self" else "cells"].setdefault(name, {}).update(out)
            print(name, kind, {k: round(v["self"]["z"] if kind != "obs" else v["z"], 2) for k, v in out.items()}, flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
    if mode in ("vms", "takahashi", "retest", "naturals_v2"): verdicts(res)
    json.dump(res, open(OUT, "w"), indent=1)
