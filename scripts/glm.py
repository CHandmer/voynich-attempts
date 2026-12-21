"""Named glyph log-linear model (GLM), pre-registered in NOTES 2026-12-02 (entropy scoreboard).
One per-character, exactly normalised log-linear model on the transformer's own stream (vms.streams.vms(): ZL3b-n paragraph
lines, EVA characters + space + newline, folio split). logits(next char) = bias + sum of weight vectors of the active named
features. No hidden layers, no embeddings. Groups (closed list, see NOTES):
  NG   spelling: last 1-4 characters since the word start (with start marker '^')
  IDX  position in word (0..6+) x last character
  XW   previous word in the line: its last 1 and last 2 characters x position in the current word (0..2); '|' if line-first
  LP   line position: word index in line (0,1,2,3+) x paragraph-first-line flag x position in word (0, 1+)
  LEN  characters so far in the line (bucket of 5) x (inside a word or not)
  DIA  Currier label (A/B/other) x last character
Development on validation only (train -> val); test is scored only at registered checkpoints.
  python -I glm.py gate     -> class gate (XW first-in on val L-words) + within-line shuffle gate -> data/out_glm_gate.json"""
import sys, json, math, random, pathlib, time, zlib
import numpy as np, torch
import os
GLM_DUTY = float(os.environ.get("GLM_DUTY", "0"))
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
from vms.ivtff import parse
from vms.streams import _sp
D = R / "data"; dev = "cuda" if torch.cuda.is_available() and "--cpu" not in sys.argv else "cpu"
torch.set_num_threads(2)

STRATA = [('A', '4', '?'), ('B', '2', 'B'), ('C', '2', 'B'), ('C', '4', '?'), ('C', '4', 'B'), ('H', '1', 'A'), ('H', '2', 'B'), ('H', '3', '?'), ('H', '3', 'B'),
          ('H', '5', 'B'), ('P', '1', 'A'), ('S', '3', 'A'), ('S', '3', 'B'), ('S', '@', 'B'), ('T', '1', 'A'), ('T', '2', 'B'), ('T', '5', 'B')]   # paragraph-text page headers I,H,L
_GAP_MISMATCH = []
GAPW = {}   # (folio, line index within the page as loaded) -> set of word indices that follow a <-> gap (round 15, 2026-12-14)
def _gap_words():
    from vms.ivtff import LOC_RE, clean
    import re as _re
    out = {}
    for raw in open(R / "data/raw/ZL3b-n.txt", encoding="latin-1"):
        m = LOC_RE.match(raw.rstrip("\n"))
        if not m or "<->" not in m.group(5): continue
        segs = m.group(5).split("<->"); n = 0; s = set()
        for j, sg in enumerate(segs):
            if j: s.add(n)
            n += len([w for w in _re.split(r"[.,]+", clean(sg)) if w])
        out[(m.group(1), m.group(2))] = (s, n)
    return out
def load(shuffle_seed=None, line_shuffle_seed=None, strata_shuffle_seed=None, stratum=False):
    """-> {split: list of pages}, page = (folio, [(words, para_start, label)]), in vms.streams.vms() order and filter"""
    split0 = json.load(open(D / "ocr/split/folio_split.json")); pages = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
        lab = {"A": 0, "B": 1}.get(l.props.get("L"), 2); ws = list(l.words)
        if stratum: lab += 3 * STRATA.index((l.props.get("I", "?"), l.props.get("H", "?"), l.props.get("L", "?")))
        if shuffle_seed is not None: random.Random(zlib.crc32(f"{shuffle_seed}:{l.page}:{l.locus}".encode())).shuffle(ws)
        if shuffle_seed is None and line_shuffle_seed is None and strata_shuffle_seed is None:
            gw = _GW.get((l.page, l.locus))
            if gw and gw[1] == len(ws): GAPW[(l.page, len(pages.get(l.page, [])))] = gw[0]
            elif gw: _GAP_MISMATCH.append((l.page, l.locus))
        pages.setdefault(l.page, []).append((ws, bool(l.para_start), lab))
    out = {"train": [], "val": [], "test": []}
    for f, ls in pages.items(): out[_sp(f, split0)].append((f, ls))
    if line_shuffle_seed is not None:   # permute lines across pages within each split, keeping each page's line count
        for k, pg in out.items():
            allines = [l for _, ls in pg for l in ls]; random.Random(line_shuffle_seed).shuffle(allines); it = iter(allines)
            out[k] = [(f, [next(it) for _ in ls]) for f, ls in pg]
    if strata_shuffle_seed is not None:   # permute lines across pages within each split AND within section x hand x dialect (page header)
        hdr = {}
        for l in parse(R / "data/raw/ZL3b-n.txt"): hdr.setdefault(l.page, (l.props.get("I", "?"), l.props.get("H", "?"), l.props.get("L", "?")))
        for k, pg in out.items():
            by = {}
            for f, ls in pg: by.setdefault(hdr.get(f), []).extend(ls)
            for v in by.values(): random.Random(strata_shuffle_seed).shuffle(v)
            its = {st: iter(v) for st, v in by.items()}
            out[k] = [(f, [next(its[hdr.get(f)]) for _ in ls]) for f, ls in pg]
        load.strata_singletons = {k: sum(1 for st in {hdr.get(f) for f, _ in pg} if sum(1 for f, _ in pg if hdr.get(f) == st) == 1) for k, pg in out.items()}
    return out

_GW = {}
LW_PLACEBO = int(os.environ["LW_PLACEBO"]) if os.environ.get("LW_PLACEBO") else None; _HDR = {}
def stream(pages):
    """-> text, per-position records for predicting text[t]: (feature keys), plus word spans (start, length incl. separator, cls, page index)"""
    text, feats, spans = [], [], []
    if LW_PLACEBO is not None:   # round 18 placebo: previous-line lengths drawn from a random line of ANOTHER page in the same split
        _rng = random.Random(LW_PLACEBO); _all = [(pi, sum(len(w) + 1 for w in ws)) for pi, (f, ls) in enumerate(pages) for ws, _, _ in ls]
        if os.environ.get("LW_PLACEBO_STRAT"):   # same-section placebo (2026-12-14): only pages with the same section x hand x dialect header
            if not _HDR:
                for l in parse(R / "data/raw/ZL3b-n.txt"): _HDR.setdefault(l.page, (l.props.get("I", "?"), l.props.get("H", "?"), l.props.get("L", "?")))
            _hp = [_HDR.get(f) for f, _ in pages]
    for pi, (f, ls) in enumerate(pages):
        pl = "|"; pf = None; pgw = None; plen = None; pmax = None; alt = [0, 0, 0, 0]   # round 19: page-so-far counts of ch, sh, k, t (completed words); round 18: previous line's length and longest line so far on the page (chars incl. separators)
        for li, (ws, pst, lab) in enumerate(ls):
            linelen = 0; prev = None; prev2 = None; gs = GAPW.get((f, li), ())
            for wi, w in enumerate(ws):
                st = len(text); sep = "\n" if wi == len(ws) - 1 else " "
                for i, c in enumerate(w + sep):
                    cur = w[:i]; feats.append((cur, prev, wi, pst, linelen, lab, prev2, pl, ws[:wi], wi in gs, plen, pmax, tuple(alt), pf, pgw)); text.append(c); linelen += 1
                alt[0] += w.count("ch"); alt[1] += w.count("sh"); alt[2] += w.count("k"); alt[3] += w.count("t")
                spans.append((st, len(w) + 1, "L" if wi else ("P" if pst else "C"), pi)); prev2 = prev; prev = w
            pgw = None if (pst or not gs) else ws[min(gs)] if min(gs) < len(ws) else None   # round 26: previous row's first word after a <-> gap
            pl = ws[-1]; plen = linelen; pf = None if pst else ws[0]   # round 25: previous line's first word (None after a paragraph-first line)
            if LW_PLACEBO is not None:
                _c = [L for q, L in _all if q != pi and (not os.environ.get("LW_PLACEBO_STRAT") or _hp[q] == _hp[pi])]
                plen = _rng.choice(_c) if _c else _rng.choice([L for q, L in _all if q != pi])   # stratum with one page: any other page (counted below)
            pmax = plen if pmax is None else max(pmax, plen)
    return "".join(text), feats, spans

def keys(rec, groups):
    cur, prev, wi, pst, linelen, lab, prev2, pl = rec[:8]; lw = rec[8] if len(rec) > 8 else (); p = "^" + cur; i = len(cur); last = p[-1]; k = []
    if "NG" in groups: k += [("NG", p[-n:]) for n in range(1, 5) if n <= len(p)]
    if "IDX" in groups: k.append(("IDX", min(i, 6), last))
    if "XW" in groups and i <= 2:
        if prev is None: k.append(("XW", i, "|"))
        else: k += [("XW1", i, prev[-1:]), ("XW2", i, prev[-2:])]
    if "LP" in groups: k.append(("LP", min(wi, 3), pst, min(i, 1)))
    if "LEN" in groups: k.append(("LEN", min(linelen, 100) // 5, i > 0))
    if "DIA" in groups: k.append(("DIA", lab % 3, last))
    if "XW3" in groups and i <= 2 and prev is not None: k.append(("XW3", i, prev[-3:]))
    if "XP" in groups and i <= 1 and prev is not None: k.append(("XP", i, prev[:1]))
    if "XWW" in groups and i == 0: k.append(("XWW", prev2[-1:] if prev2 else "|"))
    if "NG6" in groups: k += [("NG", p[-n:]) for n in (5, 6) if n <= len(p)]
    if "XL" in groups and prev is None and i <= 2: k += [("XL1", i, pl[-1:]), ("XL2", i, pl[-2:])]
    if "XWD" in groups and prev is not None and i <= 1: k.append(("XWD", i, prev[-1:], lab % 3))
    if "LEN2" in groups: k.append(("LEN2", min(linelen, 100) // 10, last))
    # round 6 (registered 2026-12-02): context outside the word acting on later characters
    if "XWA" in groups and i >= 3: k.append(("XWA", prev[-2:] if prev is not None else "|", last))
    if "DIA2" in groups and i >= 1: k.append(("DIA2", lab % 3, p[-2:]))
    if "SH" in groups: k.append(("SH", lab // 3, min(i, 3), last))   # section x hand x dialect stratum (load(stratum=True))
    if "LENP" in groups and prev is not None: k.append(("LENP", min(len(prev), 8), min(i, 8), last == p[-1]))   # neighbour word lengths
    if "LF" in groups: k.append(("LF", prev is None, min(i, 3), last))   # line-first flag (decomposition fix 2026-12-02)
    if "FG" in groups and i >= 2: k.append(("FG", cur[:1], min(i, 6), last))
    # round 7 (registered 2026-12-02): near-copies of the previous word
    if "XS" in groups and prev is not None and i >= 1:
        k.append(("XS", min(i, 6), prev[i] if i < len(prev) else "#", last))          # previous word's glyph at the same position
        k.append(("XSM", min(i, 6), prev[:i] == cur))                                  # word so far equals the previous word's prefix
    # round 11 (registered 2026-12-02, from the tier locate): previous word's glyph inventory; e-run habit along the line
    if "XG" in groups and prev is not None and 1 <= i <= 4: k += [("XG", g, min(i, 3)) for g in sorted(set(prev) & set("dskteyonlrach"))]
    if "LE" in groups and lw:
        run = len(p) - len(p.rstrip("e")); mx = max((max((len(x) for x in "".join(c if c == "e" else " " for c in w).split()), default=0) for w in lw), default=0)
        k.append(("LE", min(mx, 3), min(run, 3), last == "e"))
    # round 12 (registered 2026-12-02): learned class of the previous word (WCLASS, built on train by word_classes()) x current prefix
    if "WC" in groups and prev is not None and i <= 3: k.append(("WC", WCLASS.get(prev, WCLASS.get("#" + prev[-3:], -1)), cur))
    # round 13 (registered 2026-12-03, from the ensemble map): a learned weight per (frequent previous word x common prefix) - not a count table
    if "PWX" in groups and prev is not None and i >= 1 and cur in PWX_PRE: k.append(("PWX", prev if prev in PWX_PREV else "#", cur))
    # round 15 (registered 2026-12-14): word follows a drawing/vellum gap (<->), mirrors LF
    if "GAP" in groups and len(rec) > 9 and rec[9]: k.append(("GAP", min(i, 3), last))
    # round 18 (registered 2026-12-14): room left before the page's right margin, from earlier lines' lengths
    if "LW" in groups and len(rec) > 11: k.append(("LW", "none" if rec[10] is None else max(-10, min(4, (linelen - rec[10]) // 3)), min(i, 2)))
    # round 20 (registered 2026-12-14): alternation-aware copy. At positions where a ch/sh or k/t choice is likely (contexts from train,
    # share >= 5%), the previous word's choice and the line's latest earlier choice x last glyph x position
    if "XALT" in groups and prev is not None:
        def _ch(x, typ):
            g = [x[j] for j in range(len(x) - 1) if x[j] in "cs" and x[j + 1] == "h"] if typ == "cs" else [q for q in x if q in "kt"]
            return g[0] if g else "-"
        def _ln(typ):
            for x in reversed(lw[:-1] if lw else []):
                c_ = _ch(x, typ)
                if c_ != "-": return c_
            return "-"
        if last in "pf^lytkr": k.append(("XALT-cs", _ch(prev, "cs"), _ln("cs"), last, min(i, 2)))
        if last in "yolc^": k.append(("XALT-kt", _ch(prev, "kt"), _ln("kt"), last, min(i, 2)))
    # round 19 (registered 2026-12-14): this page's preference in the page-tracking alternations (ch vs sh, k vs t), from words so far
    if "PALT" in groups and len(rec) > 12:
        nch, nsh, nk, nt = rec[12]
        def _b(x, y): return ("n0" if x + y == 0 else ("lo" if x + y < 4 else "hi"), min(4, int(5 * (y + 0.5) / (x + y + 1))))
        k.append(("PALT-cs", _b(nch, nsh), min(i, 2), last in "^ceo"))
        k.append(("PALT-kt", _b(nk, nt), min(i, 3)))
    # round 25 (registered 2026-12-14): line-onset avoidance; previous continuation line's opening unit, for this line's first word
    if "XLF" in groups and prev is None and i <= 2 and len(rec) > 13:
        pf = rec[13]; o = next((u for u in ("cth", "ckh", "cph", "cfh", "ch", "sh") if pf and pf.startswith(u)), pf[:1] if pf else "|")
        k.append(("XLF", i, o, pst))
    if "XLG" in groups and len(rec) > 14 and rec[9] and i <= 2 and rec[14]:   # round 26: gap-start word vs the gap-start word of the row above
        g = rec[14]; o = next((u for u in ("cth", "ckh", "cph", "cfh", "ch", "sh") if g.startswith(u)), g[:1])
        k.append(("XLG", i, o))
    if "LWM" in groups and len(rec) > 11: k.append(("LWM", "none" if rec[11] is None else max(-10, min(4, (linelen - rec[11]) // 3)), min(i, 2)))
    return k

PWX_PREV, PWX_PRE = set(), set()
def pwx_sets(pages, prev_min=10, pre_min=100):
    from collections import Counter
    w = Counter(x for _, ls in pages for ws, _, _ in ls for x in ws); pc = Counter()
    for x, c in w.items():
        for j in range(1, len(x) + 1): pc[x[:j]] += c
    return {x for x, c in w.items() if c >= prev_min}, {x for x, c in pc.items() if c >= pre_min}

WCLASS = {}
def word_classes(pages, K=32, minc=3, seed=0):
    """cluster train words (count >= minc) by the distribution of the next word's first 3 glyphs ('^'-anchored, '#' = line end); words seen
    fewer times, or never, back off to the majority class of their last 3 glyphs ('#' + suffix). Train pages only."""
    from collections import Counter, defaultdict
    nx = defaultdict(Counter); cnt = Counter()
    for f, ls in pages:
        for ws, pst, lab in ls:
            for j, w in enumerate(ws):
                cnt[w] += 1; nx[w][("^" + ws[j + 1])[:3] if j + 1 < len(ws) else "#"] += 1
    W = [w for w in cnt if cnt[w] >= minc]; F = sorted({x for w in W for x in nx[w]}); fi = {x: i for i, x in enumerate(F)}
    X = np.zeros((len(W), len(F)))
    for r, w in enumerate(W):
        for x, n in nx[w].items(): X[r, fi[x]] = n
    X = np.sqrt(X / X.sum(1, keepdims=True)); rng = np.random.default_rng(seed); C = X[rng.choice(len(W), K, replace=False)]
    for _ in range(50):
        a = ((X[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
        C = np.stack([X[a == k].mean(0) if (a == k).any() else C[k] for k in range(K)])
    out = {w: int(c) for w, c in zip(W, a)}; suf = defaultdict(Counter)
    for w, c in out.items(): suf[w[-3:]][c] += cnt[w]
    for sx, cc in suf.items(): out["#" + sx] = cc.most_common(1)[0][0]
    return out

def caches(pages, V, kinds):
    """output-specific memory features, aligned with stream(): for each position and candidate char c, log(1 + count of earlier
    words (page so far: PC; previous 3 lines: RC) that start with word-so-far + c; c = space/newline means the word equals it).
    -> list of (F (T, V) float32, bucket (T,) = min(position in word, 3))"""
    ix = {c: i for i, c in enumerate(V)}; out = {k: [] for k in kinds}; bk = []; bkl = []
    for f, ls in pages:
        page = {}; recent = []
        prevline = []; u1 = {}; u2 = {}; Lp = 0; pch = "\n"; hist = []; u3 = {}; pch2 = "\n"; pp1 = {}; pp2 = {}   # PU3 (round 16): page trigram; PUP/PUP2 (round 17): position-anchored page spelling   # PU1/PU2: page-so-far char unigram/bigram counts (not word-anchored)
        for ws, pst, lab in ls:
            rc = {}; lc = {}; l1 = {}; l2 = {}; Ll = 0; lpch = "\n"; l3 = {}; lpch2 = "\n"   # PUL3 (round 16): line trigram   # PUL1/PUL2: line-so-far char unigram/bigram counts (registered round 10)
            for w in [x for l in recent for x in l]:
                for j in range(len(w) + 1):
                    key = w[:j + 1] if j < len(w) else w + "$"; rc[key] = rc.get(key, 0) + 1
            for wi, w in enumerate(ws):
                sep = "\n" if wi == len(ws) - 1 else " "
                for i, c in enumerate(w + sep):
                    cur = w[:i]; bk.append(min(i, 3)); bkl.append(min(i, 1) + 2 * min(wi, 1))
                    vc = {}
                    if "VC" in kinds:   # words of the previous line at index wi-1..wi+1 (vertical neighbours), registered 2026-12-02
                        for x in prevline[max(0, wi - 1):wi + 2]:
                            for jj in range(len(x) + 1):
                                kk = x[:jj + 1] if jj < len(x) else x + "$"; vc[kk] = vc.get(kk, 0) + 1
                    if "PU1" in kinds:
                        row = np.zeros(len(V), np.float32)
                        for ch, j in ix.items(): row[j] = math.log((u1.get(ch, 0) + 0.5) / (Lp + 0.5 * len(V)))
                        out["PU1"].append(row)
                    if "PU2" in kinds:
                        row = np.zeros(len(V), np.float32); tot = sum(u2.get((pch, ch), 0) for ch in ix)
                        for ch, j in ix.items(): row[j] = math.log((u2.get((pch, ch), 0) + 0.5) / (tot + 0.5 * len(V)))
                        out["PU2"].append(row)
                    if "PU1W" in kinds or "PU2W" in kinds:   # same, limited to the previous 256 stream chars on the page (big4's reach)
                        win = hist[-256:]; w1 = {}; w2 = {}
                        for q in range(len(win)):
                            w1[win[q]] = w1.get(win[q], 0) + 1
                            if q: w2[(win[q - 1], win[q])] = w2.get((win[q - 1], win[q]), 0) + 1
                        if "PU1W" in kinds:
                            row = np.zeros(len(V), np.float32)
                            for ch, j in ix.items(): row[j] = math.log((w1.get(ch, 0) + 0.5) / (len(win) + 0.5 * len(V)))
                            out["PU1W"].append(row)
                        if "PU2W" in kinds:
                            row = np.zeros(len(V), np.float32); tot = sum(w2.get((pch, ch), 0) for ch in ix)
                            for ch, j in ix.items(): row[j] = math.log((w2.get((pch, ch), 0) + 0.5) / (tot + 0.5 * len(V)))
                            out["PU2W"].append(row)
                    if "PU3" in kinds:   # registered 2026-12-14 round 16
                        row = np.zeros(len(V), np.float32); tot = sum(u3.get((pch2, pch, ch), 0) for ch in ix)
                        for ch, j in ix.items(): row[j] = math.log((u3.get((pch2, pch, ch), 0) + 0.5) / (tot + 0.5 * len(V)))
                        out["PU3"].append(row)
                    if "PUL3" in kinds:
                        row = np.zeros(len(V), np.float32); tot = sum(l3.get((lpch2, lpch, ch), 0) for ch in ix)
                        for ch, j in ix.items(): row[j] = math.log((l3.get((lpch2, lpch, ch), 0) + 0.5) / (tot + 0.5 * len(V)))
                        out["PUL3"].append(row)
                    ctx1 = (min(i, 6), ("^" + cur)[-1:]); ctx2 = (min(i, 6), ("^" + cur)[-2:])
                    for kk, tabp, cx in (("PUP", pp1, ctx1), ("PUP2", pp2, ctx2)):   # registered 2026-12-14 round 17
                        if kk in kinds:
                            row = np.zeros(len(V), np.float32); tot = sum(tabp.get((cx, ch), 0) for ch in ix)
                            for ch, j in ix.items(): row[j] = math.log((tabp.get((cx, ch), 0) + 0.5) / (tot + 0.5 * len(V)))
                            out[kk].append(row)
                    pp1[(ctx1, c)] = pp1.get((ctx1, c), 0) + 1; pp2[(ctx2, c)] = pp2.get((ctx2, c), 0) + 1
                    if "PUL1" in kinds:
                        row = np.zeros(len(V), np.float32)
                        for ch, j in ix.items(): row[j] = math.log((l1.get(ch, 0) + 0.5) / (Ll + 0.5 * len(V)))
                        out["PUL1"].append(row)
                    if "PUL2" in kinds:
                        row = np.zeros(len(V), np.float32); tot = sum(l2.get((lpch, ch), 0) for ch in ix)
                        for ch, j in ix.items(): row[j] = math.log((l2.get((lpch, ch), 0) + 0.5) / (tot + 0.5 * len(V)))
                        out["PUL2"].append(row)
                    l3[(lpch2, lpch, c)] = l3.get((lpch2, lpch, c), 0) + 1; lpch2 = lpch
                    l1[c] = l1.get(c, 0) + 1; l2[(lpch, c)] = l2.get((lpch, c), 0) + 1; Ll += 1; lpch = c
                    hist.append(c)
                    u3[(pch2, pch, c)] = u3.get((pch2, pch, c), 0) + 1; pch2 = pch
                    u1[c] = u1.get(c, 0) + 1; u2[(pch, c)] = u2.get((pch, c), 0) + 1; Lp += 1; pch = c
                    for k, tab in (("PC", page), ("RC", rc), ("PCL", page), ("LC", lc), ("VC", vc)):
                        if k not in kinds: continue
                        row = np.zeros(len(V), np.float32)
                        for ch, j in ix.items():
                            key = cur + ("$" if ch in " \n" else ch); n = tab.get(key, 0)
                            if n: row[j] = math.log1p(n)
                        out[k].append(row)
                for j in range(len(w) + 1):
                    key = w[:j + 1] if j < len(w) else w + "$"; page[key] = page.get(key, 0) + 1; lc[key] = lc.get(key, 0) + 1
            recent = (recent + [ws])[-3:]; prevline = ws
    return [(np.stack(out[k]), np.array(bkl if k == "PCL" else bk)) for k in kinds]

class KN:
    """interpolated Kneser-Ney character model inside words (order 5: up to 4 previous chars incl. start marker '^'; '$' = word end)"""
    def __init__(self, words, order=5, d=0.75):
        from collections import defaultdict
        self.o, self.d = order, d; self.c = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]
        for w in words:
            s = "^" + w + "$"
            for i in range(1, len(s)):
                for n in range(order):
                    if i - n < 0: break
                    h = s[i - n:i]
                    if n == order - 1 or i - n - 1 < 0: self.c[n][h][s[i]] += 1          # highest order (or BOS-limited): raw counts
                    else: self.c[n][h][s[i]] = self.c[n][h][s[i]]                          # placeholder; continuation counts below
        # continuation counts for lower orders: number of distinct left extensions
        for n in range(order - 1):
            cont = defaultdict(lambda: defaultdict(int))
            for h2, row in self.c[n + 1].items():
                for ch in row: cont[h2[1:]][ch] += 1
            for h, row in cont.items():
                for ch, v in row.items(): self.c[n][h][ch] = max(self.c[n][h][ch], 0) + v
        self.syms = sorted({ch for row in self.c[0].values() for ch in row}); self.memo = {}
    def dist(self, h):
        h = h[-(self.o - 1):]
        if h in self.memo: return self.memo[h]
        p = {ch: 1.0 / len(self.syms) for ch in self.syms}
        for n in range(0, len(h) + 1):
            row = self.c[n].get(h[len(h) - n:] if n else "")
            if not row: continue
            tot = sum(row.values())
            if tot == 0: continue
            lam = self.d * len([v for v in row.values() if v > 0]) / tot
            p = {ch: max(row.get(ch, 0) - self.d, 0) / tot + lam * p[ch] for ch in self.syms}
        self.memo[h] = p; return p

def kn_feats(feats, V, kn):
    F = np.zeros((len(feats), len(V)), np.float32); bk = np.zeros(len(feats), np.int64)
    for t, r in enumerate(feats):
        cur = r[0]; p = kn.dist("^" + cur); bk[t] = min(len(cur), 3)
        for j, ch in enumerate(V): F[t, j] = math.log(max(p.get("$" if ch in " \n" else ch, 1e-9), 1e-9))
    return F, bk

class LexKN:
    """LEX (registered 2026-12-02): the training word list as an unbounded-order prefix table; same interface as KN.dist.
    p(c | whole word so far) = count(words with prefix cur+c) / count(words with prefix cur), '$' = word ends here."""
    def __init__(self, words):
        self.c = {}
        for w in words:
            for j in range(len(w) + 1): k = w[:j]; self.c[k] = self.c.get(k, 0) + 1
            self.c[w + "$"] = self.c.get(w + "$", 0) + 1

def lex_feats(feats, V, lk):
    """log(1 + count of training words whose prefix is word-so-far + c); 0 when unseen. Bucket min(i,3)."""
    F = np.zeros((len(feats), len(V)), np.float32); bk = np.zeros(len(feats), np.int64)
    for t, r in enumerate(feats):
        cur = r[0]; bk[t] = min(len(cur), 3)
        for j, ch in enumerate(V):
            n = lk.c.get(cur + "$", 0) if ch in " \n" else lk.c.get(cur + ch, 0)
            if n: F[t, j] = math.log1p(n)
    return F, bk

class GLM:
    def __init__(self, groups, lam=3e-5, steps=400, lr=0.05):
        self.groups, self.lam, self.steps, self.lr = groups, lam, steps, lr
    def _pack(self, feats, grow=False):
        ids, offs = [], []
        for r in feats:
            offs.append(len(ids))
            for k in keys(r, self.groups):
                j = self.fid.get(k)
                if j is None and grow: j = self.fid[k] = len(self.fid)
                if j is not None: ids.append(j)
        return torch.tensor(ids, dtype=torch.long, device=dev), torch.tensor(offs, dtype=torch.long, device=dev)
    def _cache_term(self, cache):
        if not cache: return 0.0
        t = 0.0
        for (F, bk), w in zip(cache, self.cw):
            t = t + torch.as_tensor(F, device=dev) * w[torch.as_tensor(bk, device=dev)][:, None]
        return t
    def fit(self, text, feats, V, cache=None):
        self.V = V; self.ix = {c: i for i, c in enumerate(V)}; self.fid = {}
        self.cw = [torch.zeros(16, device=dev, requires_grad=True) for _ in (cache or [])]   # 16 >= 4 position buckets x 4 strength bins (GATE, round 21)
        ids, offs = self._pack(feats, grow=True); y = torch.tensor([self.ix[c] for c in text], device=dev)
        self.emb = torch.nn.EmbeddingBag(len(self.fid), len(V), mode="sum").to(dev); torch.nn.init.zeros_(self.emb.weight)
        # per-group L2 (registered 2026-12-02): self.lam may be a float or {group-key-prefix: lambda}
        grp = [k[0] for k in sorted(self.fid, key=self.fid.get)]
        lamv = [self.lam.get(g, self.lam.get("*", 1e-5)) if isinstance(self.lam, dict) else self.lam for g in grp]
        self.lamt = torch.tensor(lamv, device=dev)[:, None]
        self.b = torch.zeros(len(V), device=dev, requires_grad=True)
        opt = torch.optim.Adam(list(self.emb.parameters()) + [self.b] + self.cw, lr=self.lr)
        _t = time.time()
        for s in range(self.steps):
            lo = self.emb(ids, offs) + self.b + self._cache_term(cache); loss = torch.nn.functional.cross_entropy(lo, y) + (self.lamt * self.emb.weight ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
            if GLM_DUTY:   # shared GPU: sleep GLM_DUTY x the step time (1.0 halves the duty cycle)
                torch.cuda.synchronize(); dt = time.time() - _t; time.sleep(GLM_DUTY * dt)
            _t = time.time()
        return self
    @torch.no_grad()
    def bits(self, text, feats, cache=None):
        ids, offs = self._pack(feats); y = torch.tensor([self.ix[c] for c in text], device=dev)
        lo = self.emb(ids, offs) + self.b + self._cache_term(cache)
        return (torch.nn.functional.cross_entropy(lo, y, reduction="none") / math.log(2)).cpu().numpy()

def per_word(bits, spans, cls=None):
    v = [bits[a:a + n].sum() for a, n, c, _ in spans if cls is None or c == cls]; return float(np.mean(v)), len(v)

def boot_diff(b1, b0, spans, cls="L", B=1000, seed=0):
    """page-bootstrap 95% interval of mean per-word difference (b0 - b1 = saving) over words of class cls"""
    by = {}
    for a, n, c, pi in spans:
        if c == cls: by.setdefault(pi, []).append(b0[a:a + n].sum() - b1[a:a + n].sum())
    pg = list(by); rng = np.random.default_rng(seed); est = []
    for _ in range(B):
        s = [by[pg[i]] for i in rng.integers(0, len(pg), len(pg))]; est.append(np.sum([sum(x) for x in s]) / sum(len(x) for x in s))
    return [float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]

def run_split(groups, P, lam, V, ev="val", steps=400):
    t0 = time.time(); tr = stream(P["train"]); e = stream(P[ev]); ck = [g for g in groups if g in ("PC", "RC", "PCL", "LC", "VC", "PU1", "PU2", "PU1W", "PU2W", "PUL1", "PUL2", "PU3", "PUL3", "PUP", "PUP2")]
    ctr = caches(P["train"], V, ck) if ck else None; cev = caches(P[ev], V, ck) if ck else None
    if "KN" in groups:
        # cross-fitted on train (5 folds by page): a train position's KN feature never comes from counts that include it
        trw = [[w for ws, _, _ in ls for w in ws] for _, ls in P["train"]]; folds = [i % 5 for i in range(len(trw))]
        Ftr = np.zeros((len(tr[1]), len(V)), np.float32); Btr = np.zeros(len(tr[1]), np.int64); t0 = 0; spans_pg = []
        for pi, (_, ls) in enumerate(P["train"]):
            n = sum(len(w) + 1 for ws, _, _ in ls for w in ws); spans_pg.append((t0, t0 + n)); t0 += n
        for k in range(5):
            kn_k = KN([w for i, ws in enumerate(trw) if folds[i] != k for w in ws])
            idx = [t for i, (a0, a1) in enumerate(spans_pg) if folds[i] == k for t in range(a0, a1)]
            F, B = kn_feats([tr[1][t] for t in idx], V, kn_k); Ftr[idx] = F; Btr[idx] = B
        kn = KN([w for ws in trw for w in ws]); ctr = (ctr or []) + [(Ftr, Btr)]; cev = (cev or []) + [kn_feats(e[1], V, kn)]; ck = ck + ["KN"]
    if "XB" in groups:   # word-pair table (round 7): log1p count of training pairs (prev, w) with w starting with cur+c; cross-fitted
        def pairs(pp):
            out = []
            for _, ls in pp:
                for ws, _, _ in ls:
                    for j in range(1, len(ws)): out.append((ws[j - 1], ws[j]))
            return out
        def xb_tab(pl):
            c = {}
            for a_, w in pl:
                for j in range(len(w) + 1): k_ = (a_, w[:j]); c[k_] = c.get(k_, 0) + 1
                c[(a_, w + "$")] = c.get((a_, w + "$"), 0) + 1
            return c
        def xb_feats(feats, tab):
            F = np.zeros((len(feats), len(V)), np.float32); bk = np.zeros(len(feats), np.int64)
            for t, r in enumerate(feats):
                cur, prev = r[0], r[1]; bk[t] = min(len(cur), 3)
                if prev is None: continue
                for j, ch in enumerate(V):
                    n = tab.get((prev, cur + ("$" if ch in " \n" else ch)), 0)
                    if n: F[t, j] = math.log1p(n)
            return F, bk
        folds = [i % 5 for i in range(len(P["train"]))]
        Ftr = np.zeros((len(tr[1]), len(V)), np.float32); Btr = np.zeros(len(tr[1]), np.int64); t0 = 0; spans_pg = []
        for pi, (_, ls) in enumerate(P["train"]):
            n = sum(len(w) + 1 for ws, _, _ in ls for w in ws); spans_pg.append((t0, t0 + n)); t0 += n
        for k in range(5):
            tab = xb_tab(pairs([pg for i, pg in enumerate(P["train"]) if folds[i] != k]))
            idx = [t for i, (a0, a1) in enumerate(spans_pg) if folds[i] == k for t in range(a0, a1)]
            F, B = xb_feats([tr[1][t] for t in idx], tab); Ftr[idx] = F; Btr[idx] = B
        ctr = (ctr or []) + [(Ftr, Btr)]; cev = (cev or []) + [xb_feats(e[1], xb_tab(pairs(P["train"])))]; ck = ck + ["XB"]
    if "KNB" in groups:   # registered 2026-12-11 ((c), Casey "do all four"): KN-smoothed word-bigram completion expert, cross-fitted on 5 page folds
        def knb_tab(pp, d=0.75):
            c2 = {}; c1 = {}; succ = {}; cont = {}
            for _, ls in pp:
                for ws, _, _ in ls:
                    for j in range(1, len(ws)):
                        a_, w = ws[j - 1], ws[j]; c2[(a_, w)] = c2.get((a_, w), 0) + 1; c1[a_] = c1.get(a_, 0) + 1
            for (a_, w) in c2: succ[a_] = succ.get(a_, 0) + 1; cont[w] = cont.get(w, 0) + 1
            nb = len(c2); pre_c = {}; pre_o = {}
            for w, n in cont.items():
                pw = n / nb
                for j in range(len(w) + 1): pre_c[w[:j]] = pre_c.get(w[:j], 0.0) + pw
                pre_c[w + "$"] = pre_c.get(w + "$", 0.0) + pw
            for (a_, w), n in c2.items():
                v = (n - d) / c1[a_]
                for j in range(len(w) + 1): k_ = (a_, w[:j]); pre_o[k_] = pre_o.get(k_, 0.0) + v
                pre_o[(a_, w + "$")] = pre_o.get((a_, w + "$"), 0.0) + v
            gam = {a_: d * succ[a_] / c1[a_] for a_ in c1}
            return pre_c, pre_o, gam
        def knb_feats(feats, tab):
            pre_c, pre_o, gam = tab; F = np.zeros((len(feats), len(V)), np.float32); bk = np.zeros(len(feats), np.int64)
            for t, r in enumerate(feats):
                cur, prev = r[0], r[1]; bk[t] = min(len(cur), 3)
                g_ = gam.get(prev); pm = lambda k_: (pre_o.get((prev, k_), 0.0) + g_ * pre_c.get(k_, 0.0)) if g_ is not None else pre_c.get(k_, 0.0)
                den = pm(cur)
                if den <= 0: continue
                for j, ch in enumerate(V): F[t, j] = math.log(max(pm(cur + ("$" if ch in " \n" else ch)) / den, 1e-6))
            return F, bk
        folds = [i % 5 for i in range(len(P["train"]))]
        Ftr = np.zeros((len(tr[1]), len(V)), np.float32); Btr = np.zeros(len(tr[1]), np.int64); t0 = 0; spans_pg = []
        for pi, (_, ls) in enumerate(P["train"]):
            n = sum(len(w) + 1 for ws, _, _ in ls for w in ws); spans_pg.append((t0, t0 + n)); t0 += n
        for k in range(5):
            tab = knb_tab([pg for i, pg in enumerate(P["train"]) if folds[i] != k])
            idx = [t for i, (a0, a1) in enumerate(spans_pg) if folds[i] == k for t in range(a0, a1)]
            F, B = knb_feats([tr[1][t] for t in idx], tab); Ftr[idx] = F; Btr[idx] = B
        ctr = (ctr or []) + [(Ftr, Btr)]; cev = (cev or []) + [knb_feats(e[1], knb_tab(P["train"]))]; ck = ck + ["KNB"]
    if "LEX" in groups:   # cross-fitted like KN (5 page folds), registered 2026-12-02
        trw = [[w for ws, _, _ in ls for w in ws] for _, ls in P["train"]]; folds = [i % 5 for i in range(len(trw))]
        Ftr = np.zeros((len(tr[1]), len(V)), np.float32); Btr = np.zeros(len(tr[1]), np.int64); t0 = 0; spans_pg = []
        for pi, (_, ls) in enumerate(P["train"]):
            n = sum(len(w) + 1 for ws, _, _ in ls for w in ws); spans_pg.append((t0, t0 + n)); t0 += n
        for k in range(5):
            lk = LexKN([w for i, ws in enumerate(trw) if folds[i] != k for w in ws])
            idx = [t for i, (a0, a1) in enumerate(spans_pg) if folds[i] == k for t in range(a0, a1)]
            F, B = lex_feats([tr[1][t] for t in idx], V, lk); Ftr[idx] = F; Btr[idx] = B
        lk = LexKN([w for ws in trw for w in ws]); ctr = (ctr or []) + [(Ftr, Btr)]; cev = (cev or []) + [lex_feats(e[1], V, lk)]; ck = ck + ["LEX"]
    if "XT" in groups:   # round 22 (registered 2026-12-14): within-line trigger pairs (u earlier in the line, not the previous word) -> next word prefix; cross-fitted
        def tpairs(pp):
            out = []
            for _, ls in pp:
                for ws, _, _ in ls:
                    for j in range(2, len(ws)):
                        for u in set(ws[:j - 1]): out.append((u, ws[j]))
            return out
        def xt_tab(pl):
            c = {}
            for u, w in pl:
                for j in range(len(w) + 1): c[(u, w[:j])] = c.get((u, w[:j]), 0) + 1
                c[(u, w + "$")] = c.get((u, w + "$"), 0) + 1
            return c
        def xt_feats(feats, tab):
            F = np.zeros((len(feats), len(V)), np.float32); bk = np.zeros(len(feats), np.int64)
            for t, r in enumerate(feats):
                cur = r[0]; bk[t] = min(len(cur), 3); far = set(r[8][:-1]) if len(r) > 8 and r[8] else set()
                if not far: continue
                den = sum(tab.get((u, cur), 0) for u in far)
                for j, ch in enumerate(V):
                    num = sum(tab.get((u, cur + ("$" if ch in " \n" else ch)), 0) for u in far)
                    F[t, j] = math.log((num + 0.5) / (den + 0.5 * len(V)))
            return F, bk
        folds = [i % 5 for i in range(len(P["train"]))]
        Ftr = np.zeros((len(tr[1]), len(V)), np.float32); Btr = np.zeros(len(tr[1]), np.int64); t0 = 0; spans_pg = []
        for pi, (_, ls) in enumerate(P["train"]):
            n = sum(len(w) + 1 for ws, _, _ in ls for w in ws); spans_pg.append((t0, t0 + n)); t0 += n
        for k in range(5):
            tab = xt_tab(tpairs([pg for i, pg in enumerate(P["train"]) if folds[i] != k]))
            idx = [t for i, (a0, a1) in enumerate(spans_pg) if folds[i] == k for t in range(a0, a1)]
            F, B = xt_feats([tr[1][t] for t in idx], tab); Ftr[idx] = F; Btr[idx] = B
        ctr = (ctr or []) + [(Ftr, Btr)]; cev = (cev or []) + [xt_feats(e[1], xt_tab(tpairs(P["train"])))]; ck = ck + ["XT"]
    if "GATE" in groups and ctr:   # round 21 (registered 2026-12-14): count-cache trust by cache strength = number of earlier words consistent with the prefix
        def _gate(c):
            F, bk = c; tot = np.expm1(np.clip(F, 0, None)).sum(1); sb = np.where(tot < 0.5, 0, np.where(tot < 1.5, 1, np.where(tot < 4.5, 2, 3)))
            return (F, bk + 4 * sb)
        ctr = [(_gate(c) if nm in ("PC", "RC", "LC") else c) for nm, c in zip(ck, ctr)]; cev = [(_gate(c) if nm in ("PC", "RC", "LC") else c) for nm, c in zip(ck, cev)]
    m = GLM([g for g in groups if g not in ck], lam=lam, steps=steps).fit(tr[0], tr[1], V, ctr); b = m.bits(e[0], e[1], cev); run_split.last = m
    if os.environ.get("GLM_TRAINBITS"): run_split.last_train = (m.bits(tr[0], tr[1], ctr), tr[2])   # fit diagnosis (2026-12-14)
    return b, e, len(m.fid), time.time() - t0

if __name__ == "__main__" and sys.argv[1:2] == ["gate"]:
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0])); out = {"V": len(V)}
    base = ["NG", "IDX"]
    # 1) lambda for the base on val (the one tuning choice; reused unchanged for +XW and the shuffle gate)
    best = None
    for lam in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4):
        b, e, nf, sec = run_split(base, P, lam, V); bpc = float(b.mean()); print(f"lam {lam:g}: val {bpc:.4f} bits/char, {per_word(b, e[2])[0]:.3f} bits/word, {nf} features, {sec:.0f}s", flush=True)
        out[f"lam {lam:g}"] = bpc
        if best is None or bpc < best[1]: best = (lam, bpc)
    lam = best[0]; out["lam"] = lam
    # 2) class gate: XW first-in over the base, val later-in-line words
    b0, e, _, _ = run_split(base, P, lam, V); b1, _, nf, _ = run_split(base + ["XW"], P, lam, V)
    g = per_word(b0, e[2], "L")[0] - per_word(b1, e[2], "L")[0]; ci = boot_diff(b1, b0, e[2])
    first = float(np.mean([b0[a] - b1[a] for a, n, c, _ in e[2] if c == "L"]))
    out["gate"] = dict(base_L=per_word(b0, e[2], "L"), xw_L=per_word(b1, e[2], "L"), gain_L=g, ci95=ci, gain_first_char=first, all_base=per_word(b0, e[2]), all_xw=per_word(b1, e[2]), passes=g >= 0.12)
    print("GATE XW first-in, val L words:", json.dumps(out["gate"]), flush=True)
    # 3) shuffle gate: words shuffled within lines (all splits), same lambda
    S = load(shuffle_seed=1); c0, es, _, _ = run_split(base, S, lam, V); c1, _, _, _ = run_split(base + ["XW"], S, lam, V)
    gs = per_word(c0, es[2], "L")[0] - per_word(c1, es[2], "L")[0]; out["shuffle_gate"] = dict(gain_L=gs, passes=gs < 0.03)
    print("SHUFFLE GATE:", json.dumps(out["shuffle_gate"]), flush=True)
    json.dump(out, open(D / "out_glm_gate.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["groups"]:
    # first-in (base + g) and last-in (all - g) gains on val, all words and by class; lambda fixed from the gate
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_gate.json"))["lam"]; base = ["NG", "IDX"]; extra = ["XW", "LP", "LEN", "DIA"]; res = {}
    def score(gs):
        b, e, nf, sec = run_split(gs, P, lam, V)
        r = dict(all=per_word(b, e[2])[0], L=per_word(b, e[2], "L")[0], C=per_word(b, e[2], "C")[0], P=per_word(b, e[2], "P")[0], bpc=float(b.mean()), nf=nf)
        print("+".join(gs), json.dumps({k: round(v, 4) for k, v in r.items()}), f"{sec:.0f}s", flush=True); return r, b, e
    res["base"], b0, e = score(base); res["full"], bF, _ = score(base + extra)
    for g in extra:
        res["first " + g] = score(base + [g])[0]; r, bL, _ = score(base + [x for x in extra if x != g]); res["last " + g] = r
        res["last " + g]["ci95_all"] = boot_diff(bF, bL, e[2], cls="L")
    np.save(D / "glm_val_full_bits.npy", bF); json.dump(res, open(D / "out_glm_groups.json", "w"), indent=1)

def compare(b, tf, spans):
    """both models on the transformer's scored positions: totals, bits/word over words fully scored, page-bootstrap CI of the gap"""
    ok = ~np.isnan(tf); keep = [(a, n, c, pi) for a, n, c, pi in spans if ok[a:a + n].all()]
    g = per_word(b, keep)[0]; t = per_word(np.nan_to_num(tf), keep)[0]
    ci = boot_diff(np.nan_to_num(tf), b, [(a, n, "X", pi) for a, n, c, pi in keep], cls="X")   # mean (glm - tf) per word
    return dict(words=len(keep), glm_bpw=g, tf_bpw=t, gap_bpw=g - t, gap_ci95=ci, glm_bits=float(b[ok].sum()), tf_bits=float(tf[ok].sum()),
                by_class={c: dict(n=len([k for k in keep if k[2] == c]), glm=per_word(b, [k for k in keep if k[2] == c])[0], tf=per_word(np.nan_to_num(tf), [k for k in keep if k[2] == c])[0]) for c in "LCP"})

if __name__ == "__main__" and sys.argv[1:2] in (["devref"], ["checkpoint"]):
    # devref: val gap of the current full GLM against the transformer (development number, may be consulted freely)
    # checkpoint: TEST gap; registered use only; appends to reports/entropy_history.jsonl
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_gate.json"))["lam"]; groups = sys.argv[2].split("+") if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else ["NG", "IDX", "XW", "LP", "LEN", "DIA"]
    ev = "val" if sys.argv[1] == "devref" else "test"; b, e, nf, _ = run_split(groups, P, lam, V, ev=ev); tf = np.load(D / f"glm_tf_{ev}.npy")
    assert len(tf) == len(e[0]), (len(tf), len(e[0]))
    r = compare(b, tf, e[2]); r.update(split=ev, groups="+".join(groups), features=nf, lam=lam); print(json.dumps(r, indent=1), flush=True)
    json.dump(r, open(D / f"out_glm_{sys.argv[1]}.json", "w"), indent=1)
    if ev == "test":
        import subprocess, datetime
        h = dict(date=datetime.date.today().isoformat(), commit=subprocess.run(["git", "-C", str(R), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                 groups=r["groups"], named_bpw=r["glm_bpw"], tf_bpw=r["tf_bpw"], gap_bpw=r["gap_bpw"], gap_ci95=r["gap_ci95"], words=r["words"])
        open(R / "reports/entropy_history.jsonl", "a").write(json.dumps(h) + "\n")

if __name__ == "__main__" and sys.argv[1:2] == ["round2"]:
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_gate.json"))["lam"]; full = ["NG", "IDX", "XW", "LP", "LEN", "DIA"]; res = {}
    bF, e, _, _ = run_split(full, P, lam, V); res["full"] = per_word(bF, e[2])[0]; print("full", res["full"], flush=True)
    for g in ["XW3", "XP", "XWW", "NG6", "LEN2"]:
        b, _, nf, _ = run_split(full + [g], P, lam, V); ci = boot_diff(b, bF, [(a, n, "X", pi) for a, n, c, pi in e[2]], cls="X")
        res[g] = dict(bpw=per_word(b, e[2])[0], gain=res["full"] - per_word(b, e[2])[0], ci95=ci, L=per_word(bF, e[2], "L")[0] - per_word(b, e[2], "L")[0])
        print(g, json.dumps(res[g]), flush=True)
    json.dump(res, open(D / "out_glm_round2.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round3"]:
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_gate.json"))["lam"]; full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP"]; res = {}
    bF, e, _, _ = run_split(full, P, lam, V); res["full+XP"] = per_word(bF, e[2])[0]; print("full+XP", res["full+XP"], flush=True)
    for g in ["PC", "RC"]:
        b, _, _, _ = run_split(full + [g], P, lam, V); ci = boot_diff(b, bF, [(a, n, "X", pi) for a, n, c, pi in e[2]], cls="X")
        res[g] = dict(bpw=per_word(b, e[2])[0], gain=res["full+XP"] - per_word(b, e[2])[0], ci95=ci, weights=[w.detach().cpu().tolist() for w in run_split.last.cw])
        print(g, json.dumps(res[g]), flush=True)
    S = load(line_shuffle_seed=1); s0, es, _, _ = run_split(full, S, lam, V)
    for g in ["PC", "RC"]:
        s1, _, _, _ = run_split(full + [g], S, lam, V); res["lineshuffle " + g] = per_word(s0, es[2])[0] - per_word(s1, es[2])[0]; print("line-shuffle gain", g, res["lineshuffle " + g], flush=True)
    json.dump(res, open(D / "out_glm_round3.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round4"]:
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_gate.json"))["lam"]; full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]; res = {}
    bF, e, _, _ = run_split(full, P, lam, V); res["cp2"] = per_word(bF, e[2])[0]; print("cp2", res["cp2"], flush=True)
    for g, rep in (("XL", None), ("XWD", None), ("PCL", "PC")):
        gs = [x for x in full if x != rep] + [g]; b, _, _, _ = run_split(gs, P, lam, V); ci = boot_diff(b, bF, [(a, n, "X", pi) for a, n, c, pi in e[2]], cls="X")
        res[g] = dict(bpw=per_word(b, e[2])[0], gain=res["cp2"] - per_word(b, e[2])[0], ci95=ci, C=per_word(bF, e[2], "C")[0] - per_word(b, e[2], "C")[0], L=per_word(bF, e[2], "L")[0] - per_word(b, e[2], "L")[0])
        print(g, json.dumps(res[g]), flush=True)
    S = load(line_shuffle_seed=1); s0, es, _, _ = run_split(full, S, lam, V); s1, _, _, _ = run_split(full + ["XL"], S, lam, V)
    res["lineshuffle XL"] = per_word(s0, es[2])[0] - per_word(s1, es[2])[0]; print("line-shuffle XL", res["lineshuffle XL"], flush=True)
    json.dump(res, open(D / "out_glm_round4.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round5"]:
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_gate.json"))["lam"]; full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]; res = {}
    bF, e, _, _ = run_split(full, P, lam, V); res["cp2"] = per_word(bF, e[2])[0]
    b, _, _, _ = run_split(full + ["KN"], P, lam, V); ci = boot_diff(b, bF, [(a, n, "X", pi) for a, n, c, pi in e[2]], cls="X")
    res["KN"] = dict(bpw=per_word(b, e[2])[0], gain=res["cp2"] - per_word(b, e[2])[0], ci95=ci, weights=[w.detach().cpu().tolist() for w in run_split.last.cw])
    print("KN", json.dumps(res["KN"]), flush=True); np.save(D / "glm_cp2kn_val_bits.npy", b)
    json.dump(res, open(D / "out_glm_round5.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["lamtune"]:
    # per-group lambda by coordinate search on val (registered 2026-12-02), then a convergence check at 3x steps; feature-key prefixes:
    # NG, IDX, XW (XW, XW1, XW2), LP, LEN, DIA, XP
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0])); full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]
    keys_ = ["NG", "IDX", "XW1", "XW2", "XW", "LP", "LEN", "DIA", "XP"]; lam = {k: 1e-5 for k in keys_}; lam["*"] = 1e-5
    def ev(l, steps=400): b, e, _, _ = run_split(full, P, l, V, steps=steps); return per_word(b, e[2])[0]
    best = ev(lam); print("start", best, flush=True); hist = [("start", best)]
    for rnd in range(2):
        for k in keys_:
            for f in (0.3, 3.0):
                l2 = dict(lam); l2[k] = lam[k] * f; v = ev(l2)
                if v < best - 1e-4: best, lam = v, l2; print("  ", k, "->", l2[k], round(best, 4), flush=True)
            hist.append((f"{rnd}:{k}", best))
    conv = ev(lam, steps=1200); print("tuned", best, "at 3x steps", conv, flush=True)
    json.dump(dict(lam=lam, val_bpw=best, val_bpw_3x=conv, hist=hist), open(D / "out_glm_lamtune.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["rescore"]:
    # registered 2026-12-02: XW3, XWD, NG6 re-scored under the tuned per-group lambdas (new groups take the default '*')
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0])); full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]
    lam = json.load(open(D / "out_glm_lamtune.json"))["lam"]; res = {}
    bF, e, _, _ = run_split(full, P, lam, V); res["tuned"] = per_word(bF, e[2])[0]; print("tuned", res["tuned"], flush=True)
    for g in ["XW3", "XWD", "NG6"]:
        b, _, _, _ = run_split(full + [g], P, lam, V); ci = boot_diff(b, bF, [(a, n, "X", pi) for a, n, c, pi in e[2]], cls="X")
        res[g] = dict(gain=res["tuned"] - per_word(b, e[2])[0], ci95=ci); print(g, json.dumps(res[g]), flush=True)
    json.dump(res, open(D / "out_glm_rescore.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["lex"]:
    # registered 2026-12-02: LEX added to the tuned CP2 model on val; adopt if >= 0.02 bits/word with page-bootstrap CI excluding 0 (all words)
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0])); full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]
    lam = json.load(open(D / "out_glm_lamtune.json"))["lam"]
    b0, e, _, _ = run_split(full, P, lam, V); b1, _, _, _ = run_split(full + ["LEX"], P, lam, V)
    sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]; g = per_word(b0, e[2])[0] - per_word(b1, e[2])[0]
    res = dict(base=per_word(b0, e[2])[0], lex=per_word(b1, e[2])[0], gain=g, ci95=boot_diff(b1, b0, sp, "X")); print(json.dumps(res), flush=True)
    np.save(D / "glm_lex_val_bits.npy", b1); json.dump(res, open(D / "out_glm_lex.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round6"]:
    # registered 2026-12-02: XWA, DIA2, FG first-in over the tuned CP2 model on val (all words), new groups at lambda '*'
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0])); full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]
    lam = json.load(open(D / "out_glm_lamtune.json"))["lam"]; res = {}
    b0, e, _, _ = run_split(full, P, lam, V); res["base"] = per_word(b0, e[2])[0]; sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    for g in ["XWA", "DIA2", "FG", "XWA+DIA2+FG"]:
        b, _, _, _ = run_split(full + g.split("+"), P, lam, V)
        res[g] = dict(gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print(g, json.dumps(res[g]), flush=True)
    json.dump(res, open(D / "out_glm_round6.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round7"]:
    # registered 2026-12-02: XS, XB first-in over tuned CP2 on val (all words); also gain on later-in-line words
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0])); full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]
    lam = json.load(open(D / "out_glm_lamtune.json"))["lam"]; res = {}
    b0, e, _, _ = run_split(full, P, lam, V); res["base"] = per_word(b0, e[2])[0]; sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    for g in ["XS", "XB", "XS+XB"]:
        b, _, _, _ = run_split(full + g.split("+"), P, lam, V); np.save(D / f"glm_round7_{g}_val_bits.npy", b)
        res[g] = dict(gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"), gain_L=per_word(b0, e[2], "L")[0] - per_word(b, e[2], "L")[0]); print(g, json.dumps(res[g]), flush=True)
    json.dump(res, open(D / "out_glm_round7.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["rescore2"]:
    # advisor 2026-12-02: wide-CI round 6-7 groups re-scored with the new group's lambda at 1e-4 and 1e-3 (tuned lambdas for the rest)
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0])); full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]
    lam0 = json.load(open(D / "out_glm_lamtune.json"))["lam"]; res = {}
    b0, e, _, _ = run_split(full, P, lam0, V); base = per_word(b0, e[2])[0]; sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    for g, keys_ in [("DIA2", ["DIA2"]), ("XS", ["XS", "XSM"]), ("XB", ["XB"])]:
        for lv in (1e-4, 1e-3):
            lam = dict(lam0); [lam.__setitem__(k, lv) for k in keys_]
            b, _, _, _ = run_split(full + [g], P, lam, V); r = dict(gain=base - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"))
            res[f"{g}@{lv}"] = r; print(g, lv, json.dumps(r), flush=True)
    json.dump(res, open(D / "out_glm_rescore2.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["bundle8"]:
    # registered 2026-12-02: DIA2 + XS (+XSM) at lambda 1e-4 and XB together, first-in over tuned CP2 on val; adoption rule as before
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0])); full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC"]
    lam = json.load(open(D / "out_glm_lamtune.json"))["lam"]; lam.update(DIA2=1e-4, XS=1e-4, XSM=1e-4)
    b0, e, _, _ = run_split(full, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    b, _, _, _ = run_split(full + ["DIA2", "XS", "XB"], P, lam, V); np.save(D / "glm_bundle8_val_bits.npy", b)
    r = dict(base=per_word(b0, e[2])[0], bundle=per_word(b, e[2])[0], gain=per_word(b0, e[2])[0] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"), lam=lam)
    print(json.dumps(r), flush=True); json.dump(r, open(D / "out_glm_bundle8.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["checkpoint3"]:
    # registered 2026-12-02: CP2 groups + DIA2 + XS + XB, lambdas from bundle8; TEST, once; gap vs single ref and vs big4 ensemble
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle8.json"))["lam"]; groups = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB"]
    b, e, nf, _ = run_split(groups, P, lam, V, ev="test"); np.save(D / "glm_cp3_test_bits.npy", b)
    r1 = compare(b, np.load(D / "glm_tf_test.npy"), e[2]); r2 = compare(b, np.load(D / "glm_floor_big4_test.npy"), e[2])
    print("vs single", json.dumps({k: r1[k] for k in ("glm_bpw", "tf_bpw", "gap_bpw", "gap_ci95", "words")}), flush=True)
    print("vs big4", json.dumps({k: r2[k] for k in ("glm_bpw", "tf_bpw", "gap_bpw", "gap_ci95", "words")}), flush=True)
    json.dump(dict(single=r1, big4=r2, groups=groups, lam=lam), open(D / "out_glm_checkpoint3.json", "w"), indent=1)
    import subprocess, datetime
    h = dict(date=datetime.date.today().isoformat(), commit=subprocess.run(["git", "-C", str(R), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
             groups="+".join(groups), named_bpw=r1["glm_bpw"], tf_bpw=r1["tf_bpw"], gap_bpw=r1["gap_bpw"], gap_ci95=r1["gap_ci95"], words=r1["words"],
             floor_strong_bpw=r2["tf_bpw"], gap_strong_bpw=r2["gap_bpw"], gap_strong_ci95=r2["gap_ci95"])
    open(R / "reports/entropy_history.jsonl", "a").write(json.dumps(h) + "\n")

if __name__ == "__main__" and sys.argv[1:2] == ["round8"]:
    # registered 2026-12-02: LENP (prev word length x position), LC (current-line-so-far cache), VC (previous line's words at index wi-1..wi+1)
    # first-in over CP3 model on val; new indicator groups at lambda 1e-4
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB"]; lam = json.load(open(D / "out_glm_bundle8.json"))["lam"]; lam["LENP"] = 1e-4; res = {}
    b0, e, _, _ = run_split(full, P, lam, V); res["base"] = per_word(b0, e[2])[0]; sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    for g in ["LENP", "LC", "VC"]:
        b, _, _, _ = run_split(full + [g], P, lam, V)
        res[g] = dict(gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print(g, json.dumps(res[g]), flush=True)
    json.dump(res, open(D / "out_glm_round8.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["bundle9"]:
    # registered 2026-12-02: LENP (lambda 1e-4) + LC together over CP3 on val; adoption rule as before
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB"]; lam = json.load(open(D / "out_glm_bundle8.json"))["lam"]; lam["LENP"] = 1e-4
    b0, e, _, _ = run_split(full, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    b, _, _, _ = run_split(full + ["LENP", "LC"], P, lam, V)
    r = dict(gain=per_word(b0, e[2])[0] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"), lam=lam); print(json.dumps(r)[:200], flush=True)
    json.dump(r, open(D / "out_glm_bundle9.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["rescore3"]:
    # registered 2026-12-02: round 2/4 rejects re-scored at lambda 1e-4 over CP3 on val (they had run at 1e-5)
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB"]; lam = json.load(open(D / "out_glm_bundle8.json"))["lam"]
    lam.update(XWD=1e-4, XW3=1e-4, LEN2=1e-4, XL1=1e-4, XL2=1e-4); res = {}
    b0, e, _, _ = run_split(full, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]; base = per_word(b0, e[2])[0]
    for g in ["XWD", "XW3", "LEN2", "XL"]:
        b, _, _, _ = run_split(full + [g], P, lam, V); res[g] = dict(gain=base - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print(g, json.dumps(res[g]), flush=True)
    json.dump(res, open(D / "out_glm_rescore3.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round9"]:
    # registered 2026-12-02: new inputs PU1 (page-so-far glyph frequencies), PU2 (page-so-far glyph bigrams given the previous stream char),
    # first-in over CP3 on val, and together
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB"]; lam = json.load(open(D / "out_glm_bundle8.json"))["lam"]; res = {}
    b0, e, _, _ = run_split(full, P, lam, V); res["base"] = per_word(b0, e[2])[0]; sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    for g in ["PU1", "PU2", "PU1+PU2"]:
        b, _, _, _ = run_split(full + g.split("+"), P, lam, V); np.save(D / f"glm_round9_{g}_val_bits.npy", b)
        res[g] = dict(gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print(g, json.dumps(res[g]), flush=True)
    json.dump(res, open(D / "out_glm_round9.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["bundle10"]:
    # registered 2026-12-02: XWD + XW3 + LEN2 + LENP (all lambda 1e-4) + LC over CP3 on val; adoption rule as before
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB"]; lam = json.load(open(D / "out_glm_bundle8.json"))["lam"]
    lam.update(XWD=1e-4, XW3=1e-4, LEN2=1e-4, LENP=1e-4)
    b0, e, _, _ = run_split(full, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    b, _, _, _ = run_split(full + ["XWD", "XW3", "LEN2", "LENP", "LC"], P, lam, V); np.save(D / "glm_bundle10_val_bits.npy", b)
    r = dict(gain=per_word(b0, e[2])[0] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"), lam=lam); print(json.dumps(r)[:160], flush=True)
    json.dump(r, open(D / "out_glm_bundle10.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["pugate"]:
    # registered 2026-12-02: PU1+PU2 gain over CP3 on val with lines shuffled across pages (within each split); page locality gate
    P = load(line_shuffle_seed=7); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    full = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB"]; lam = json.load(open(D / "out_glm_bundle8.json"))["lam"]
    b0, e, _, _ = run_split(full, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    b, _, _, _ = run_split(full + ["PU1", "PU2"], P, lam, V)
    r = dict(gain=per_word(b0, e[2])[0] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print("shuffled", json.dumps(r), flush=True)
    json.dump(r, open(D / "out_glm_pugate.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["checkpoint4"]:
    # registered 2026-12-02: CP3 + bundle10 (XWD, XW3, LEN2, LENP, LC) + PU1 + PU2; TEST once; vs single ref and big4
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    groups = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2"]
    bv, ev_, _, _ = run_split(groups, P, lam, V, ev="val"); np.save(D / "glm_cp4_val_bits.npy", bv); print("val (dev)", per_word(bv, ev_[2])[0], flush=True)
    b, e, nf, _ = run_split(groups, P, lam, V, ev="test"); np.save(D / "glm_cp4_test_bits.npy", b)
    r1 = compare(b, np.load(D / "glm_tf_test.npy"), e[2]); r2 = compare(b, np.load(D / "glm_floor_big4_test.npy"), e[2])
    print("vs single", json.dumps({k: r1[k] for k in ("glm_bpw", "tf_bpw", "gap_bpw", "gap_ci95", "words")}), flush=True)
    print("vs big4", json.dumps({k: r2[k] for k in ("glm_bpw", "tf_bpw", "gap_bpw", "gap_ci95", "words")}), flush=True)
    json.dump(dict(single=r1, big4=r2, groups=groups, lam=lam, val=per_word(bv, ev_[2])[0]), open(D / "out_glm_checkpoint4.json", "w"), indent=1)
    import subprocess, datetime
    h = dict(date=datetime.date.today().isoformat(), commit=subprocess.run(["git", "-C", str(R), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
             groups="+".join(groups), named_bpw=r1["glm_bpw"], tf_bpw=r1["tf_bpw"], gap_bpw=r1["gap_bpw"], gap_ci95=r1["gap_ci95"], words=r1["words"],
             floor_strong_bpw=r2["tf_bpw"], gap_strong_bpw=r2["gap_bpw"], gap_strong_ci95=r2["gap_ci95"])
    open(R / "reports/entropy_history.jsonl", "a").write(json.dumps(h) + "\n")

if __name__ == "__main__" and sys.argv[1:2] == ["pucheck"]:
    # registered 2026-12-02 (advisor): (a) PU limited to 256 chars (PU1W+PU2W) vs full-page PU over CP3+bundle10 on val;
    # (b) PU1+PU2 gain under a line shuffle WITHIN section x hand x dialect; (c) CP4 mixed into big4 (a on val) -> test floor
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    base = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC"]
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]; res = {}
    b0, e, _, _ = run_split(base, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    for g in (["PU1", "PU2"], ["PU1W", "PU2W"]):
        b, _, _, _ = run_split(base + g, P, lam, V); res["+".join(g)] = dict(gain=per_word(b0, e[2])[0] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"))
        print("+".join(g), json.dumps(res["+".join(g)]), flush=True)
    Ps = load(strata_shuffle_seed=7); b0s, es, _, _ = run_split(base, Ps, lam, V); b1s, _, _, _ = run_split(base + ["PU1", "PU2"], Ps, lam, V)
    sps = [(a, n, "X", pi) for a, n, c, pi in es[2]]
    res["strata_shuffled"] = dict(gain=per_word(b0s, es[2])[0] - per_word(b1s, es[2])[0], ci95=boot_diff(b1s, b0s, sps, "X"), singletons=load.strata_singletons)
    print("strata_shuffled", json.dumps(res["strata_shuffled"]), flush=True)
    gv = np.load(D / "glm_cp4_val_bits.npy"); gt = np.load(D / "glm_cp4_test_bits.npy"); tv = np.load(D / "glm_floor_big4_val.npy"); tt = np.load(D / "glm_floor_big4_test.npy")
    mix = lambda a, tf, g: -np.log2(a * 2.0 ** -tf + (1 - a) * 2.0 ** -g); ok = ~np.isnan(tv); grid = np.linspace(0, 1, 21)
    a = float(grid[int(np.argmin([np.mean(mix(x, tv[ok], gv[ok])) for x in grid]))]); mt = mix(a, np.nan_to_num(tt), gt); mt[np.isnan(tt)] = np.nan
    et = stream(P["test"]); r = compare(gt, mt, et[2]); res["interp"] = dict(a=a, floor_bpw=r["tf_bpw"], gap=r["gap_bpw"], gap_ci95=r["gap_ci95"])
    print("interp", json.dumps(res["interp"]), flush=True)
    json.dump(res, open(D / "out_glm_pucheck.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["sh"]:
    # registered 2026-12-02: SH (section x hand x dialect stratum x position bucket x previous char) added to CP4 on val, lambda 1e-4
    P = load(stratum=True); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]; lam["SH"] = 1e-4
    groups = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2"]
    b0, e, _, _ = run_split(groups, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    b, _, _, _ = run_split(groups + ["SH"], P, lam, V); np.save(D / "glm_sh_val_bits.npy", b)
    r = dict(base=per_word(b0, e[2])[0], sh=per_word(b, e[2])[0], gain=per_word(b0, e[2])[0] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print(json.dumps(r), flush=True)
    json.dump(r, open(D / "out_glm_sh.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round10"]:
    # registered 2026-12-02: targets the CP4 tiers left (prev word 0.072, rest of line 0.077). Each added to CP4 on val, lambda 1e-4:
    # PUL = PUL1+PUL2 (current-line-so-far glyph and glyph-pair climate); XWA (previous word's last two glyphs x this glyph, positions >= 3)
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XWA"]: lam[g] = 1e-4
    cp4 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2"]
    b0, e, _, _ = run_split(cp4, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]; res = dict(base=per_word(b0, e[2])[0])
    for name, add in [("PUL", ["PUL1", "PUL2"]), ("XWA", ["XWA"])]:
        b, _, _, _ = run_split(cp4 + add, P, lam, V)
        res[name] = dict(bpw=per_word(b, e[2])[0], gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(D / "out_glm_round10.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round11"]:
    # registered 2026-12-02: from glm_tier_locate. Each added to CP4 on val, lambda 1e-4. XG = previous word's glyph set x position 1-4
    # (prev tier is carried by target d/s at positions 1-3, mostly when the previous word is NEW to the page); LE = longest e-run among
    # earlier words on the line x current e-run (line tier is carried by target e and the separator, words 2+ of the line)
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["XG", "LE"]: lam[g] = 1e-4
    cp4 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2"]
    b0, e, _, _ = run_split(cp4, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]; res = dict(base=per_word(b0, e[2])[0])
    for name, add in [("XG", ["XG"]), ("LE", ["LE"])]:
        b, _, _, _ = run_split(cp4 + add, P, lam, V)
        res[name] = dict(bpw=per_word(b, e[2])[0], gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print(name, json.dumps(res[name]), flush=True)
    json.dump(res, open(D / "out_glm_round11.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round12"]:
    # registered 2026-12-02: WC = learned class of the previous word (32 k-means classes on train, by next word's first 3 glyphs; unseen words
    # back off to their suffix's majority class) x current prefix, positions 0-3. Added to CP4 on val, lambda 1e-4, usual rule.

    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    WCLASS.update(word_classes(P["train"]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]; lam["WC"] = 1e-4
    cp4 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2"]
    b0, e, _, _ = run_split(cp4, P, lam, V); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]; res = dict(base=per_word(b0, e[2])[0])
    b, _, _, _ = run_split(cp4 + ["WC"], P, lam, V); np.save(D / "glm_wc_val_bits.npy", b)
    res["WC"] = dict(bpw=per_word(b, e[2])[0], gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X")); print("WC", json.dumps(res["WC"]), flush=True)
    json.dump(res, open(D / "out_glm_round12.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["checkpoint5"]:
    # registered 2026-12-02 (rule change: banks the sub-bar pile): CP5 = CP4 + PUL1 + PUL2 + XG + XWA at lambda 1e-4, no tuning.
    # Joint val fit is go/no-go only (gain over CP4 >= 0.02). If go: TEST once; judge = paired CP5 - CP4 on test (page bootstrap);
    # history row vs single ref, big4, and the mixture floor recomputed with CP5 (a chosen on val).
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA"]: lam[g] = 1e-4
    cp4 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2"]
    groups = cp4 + ["PUL1", "PUL2", "XG", "XWA"]
    gv4 = np.load(D / "glm_cp4_val_bits.npy"); bv, ev_, _, _ = run_split(groups, P, lam, V, ev="val"); np.save(D / "glm_cp5_val_bits.npy", bv)
    gain_v = per_word(gv4, ev_[2])[0] - per_word(bv, ev_[2])[0]; print("val gain over CP4", gain_v, flush=True)
    res = dict(groups=groups, lam=lam, val_gain=gain_v, go=bool(gain_v >= 0.02))
    if res["go"]:
        b, e, _, _ = run_split(groups, P, lam, V, ev="test"); np.save(D / "glm_cp5_test_bits.npy", b); gt4 = np.load(D / "glm_cp4_test_bits.npy")
        spt = [(a, n, "X", pi) for a, n, c, pi in e[2]]
        res["test_gain"] = dict(gain=per_word(gt4, e[2])[0] - per_word(b, e[2])[0], ci95=boot_diff(b, gt4, spt, "X")); print("test gain", json.dumps(res["test_gain"]), flush=True)
        r1 = compare(b, np.load(D / "glm_tf_test.npy"), e[2]); r2 = compare(b, np.load(D / "glm_floor_big4_test.npy"), e[2])
        tv = np.load(D / "glm_floor_big4_val.npy"); tt = np.load(D / "glm_floor_big4_test.npy")
        mix = lambda a, tf, g: -np.log2(a * 2.0 ** -tf + (1 - a) * 2.0 ** -g); ok = ~np.isnan(tv); grid = np.linspace(0, 1, 21)
        a = float(grid[int(np.argmin([np.mean(mix(x, tv[ok], bv[ok])) for x in grid]))]); mt = mix(a, np.nan_to_num(tt), b); mt[np.isnan(tt)] = np.nan
        r3 = compare(b, mt, e[2]); res.update(single=r1, big4=r2, mix=dict(a=a, floor_bpw=r3["tf_bpw"], gap=r3["gap_bpw"], gap_ci95=r3["gap_ci95"]))
        for k, r in (("single", r1), ("big4", r2), ("mix", r3)): print("vs", k, json.dumps({x: r[x] for x in ("glm_bpw", "tf_bpw", "gap_bpw", "gap_ci95")}), flush=True)
        import subprocess, datetime
        h = dict(date=datetime.date.today().isoformat(), commit=subprocess.run(["git", "-C", str(R), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                 groups="+".join(groups), named_bpw=r1["glm_bpw"], tf_bpw=r1["tf_bpw"], gap_bpw=r1["gap_bpw"], gap_ci95=r1["gap_ci95"], words=r1["words"],
                 floor_strong_bpw=r2["tf_bpw"], gap_strong_bpw=r2["gap_bpw"], gap_strong_ci95=r2["gap_ci95"], floor_mix_bpw=r3["tf_bpw"], gap_mix_bpw=r3["gap_bpw"], gap_mix_ci95=r3["gap_ci95"])
        open(R / "reports/entropy_history.jsonl", "a").write(json.dumps(h) + "\n")
    json.dump(res, open(D / "out_glm_checkpoint5.json", "w"), indent=1, default=float)

if __name__ == "__main__" and sys.argv[1:2] == ["round13"]:
    # registered 2026-12-03: PWX = (previous word if train count >= 10 else '#') x (word-so-far, if it is a train prefix seen >= 100 times), i >= 1.
    # Aimed at the ensemble map (D concentrated on common prefixes and after frequent previous words). Added to CP5 on val, lambda 1e-4, usual rule.
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    a_, b_ = pwx_sets(P["train"]); PWX_PREV.update(a_); PWX_PRE.update(b_)
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PWX"]: lam[g] = 1e-4
    cp5 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
    b0 = np.load(D / "glm_cp5_val_bits.npy"); e = stream(P["val"]); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]; res = dict(base=per_word(b0, e[2])[0], n_prev=len(PWX_PREV), n_pre=len(PWX_PRE))
    b, _, nf, _ = run_split(cp5 + ["PWX"], P, lam, V); np.save(D / "glm_pwx_val_bits.npy", b)
    res["PWX"] = dict(bpw=per_word(b, e[2])[0], gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"), features=nf); print("PWX", json.dumps(res["PWX"]), flush=True)
    json.dump(res, open(D / "out_glm_round13.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round14"]:
    # registered 2026-12-11: KNB added to CP5 on val, lambda 1e-4; adopt if >= 0.02 bits/word with page-bootstrap CI > 0, then one test checkpoint
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "KNB"]: lam[g] = 1e-4
    cp5 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
    b0 = np.load(D / "glm_cp5_val_bits.npy"); e = stream(P["val"]); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]; res = dict(base=per_word(b0, e[2])[0])
    b, _, nf, _ = run_split(cp5 + ["KNB"], P, lam, V); np.save(D / "glm_knb_val_bits.npy", b)
    res["KNB"] = dict(bpw=per_word(b, e[2])[0], gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"), features=nf); print("KNB", json.dumps(res["KNB"]), flush=True)
    json.dump(res, open(D / "out_glm_round14.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round15"]:
    # registered 2026-12-14: GAP added to CP5 on val, lambda 1e-4; adopt if >= 0.02 bits/word with page-bootstrap CI > 0, then one test checkpoint
    _GW.update(_gap_words()); P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "GAP"]: lam[g] = 1e-4
    cp5 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
    b0 = np.load(D / "glm_cp5_val_bits.npy"); e = stream(P["val"]); sp = [(a, n, "X", pi) for a, n, c, pi in e[2]]
    res = dict(base=per_word(b0, e[2])[0], gap_lines=len(GAPW), gap_line_mismatch=len(_GAP_MISMATCH), val_gap_words=sum(1 for r in e[1] if len(r) > 9 and r[9] and r[0] == ""))
    print("gap lines", len(GAPW), "mismatch", len(_GAP_MISMATCH), "val gap words", res["val_gap_words"], flush=True)
    b, _, nf, _ = run_split(cp5 + ["GAP"], P, lam, V); np.save(D / "glm_gap_val_bits.npy", b)
    res["GAP"] = dict(bpw=per_word(b, e[2])[0], gain=res["base"] - per_word(b, e[2])[0], ci95=boot_diff(b, b0, sp, "X"), features=nf); print("GAP", json.dumps(res["GAP"]), flush=True)
    json.dump(res, open(D / "out_glm_round15.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round16"]:
    # registered 2026-12-14: PU3 / PUL3 / both added to CP5; selection on val HALF A only (even page index); best arm with CI > 0 is banked
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3"]: lam[g] = 1e-4
    cp5 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
    b0 = np.load(D / "glm_cp5_val_bits.npy"); e = stream(P["val"]); S = e[0]
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    # not-yet-on-page mid-line words (half A)
    nov = []; seen = set(); pp = None
    for a, n, c, pi in e[2]:
        if pi != pp: seen = set(); pp = pi
        w = S[a:a + n - 1]
        if pi % 2 == 0 and c == "L" and w not in seen: nov.append((a, n, "X", pi))
        seen.add(w)
    res = dict(base_halfA=per_word(b0, spA)[0], n_halfA=len(spA), n_novel=len(nov))
    for name, extra in (("CP5_rerun", []), ("PU3", ["PU3"]), ("PUL3", ["PUL3"]), ("PU3+PUL3", ["PU3", "PUL3"])):   # rerun = determinism check of the saved base
        b, _, nf, _ = run_split(cp5 + extra, P, lam, V); np.save(D / f"glm_r16_{name.replace('+', '_')}_val_bits.npy", b)
        res[name] = dict(gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"),
                         gain_novel=per_word(b0, nov)[0] - per_word(b, nov)[0], ci95_novel=boot_diff(b, b0, nov, "X"), features=nf)
        print(name, json.dumps(res[name]), flush=True)
    ok = [k for k in ("PU3", "PUL3", "PU3+PUL3") if res[k]["ci95"][0] > 0]
    res["banked"] = max(ok, key=lambda k: res[k]["gain"]) if ok else None; print("banked", res["banked"])
    json.dump(res, open(R / "reports/glm_round16.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round17"]:
    # registered 2026-12-14: PUP / PUP2 / both added to CP5 (no PU3 pile); selection on val HALF A only; best arm with CI > 0 is banked
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PUP", "PUP2"]: lam[g] = 1e-4
    cp5 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
    b0 = np.load(D / "glm_cp5_val_bits.npy"); e = stream(P["val"]); S = e[0]
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    nov = []; seen = set(); pp = None
    for a, n, c, pi in e[2]:
        if pi != pp: seen = set(); pp = pi
        w = S[a:a + n - 1]
        if pi % 2 == 0 and c == "L" and w not in seen: nov.append((a, n, "X", pi))
        seen.add(w)
    res = dict(base_halfA=per_word(b0, spA)[0], n_halfA=len(spA), n_novel=len(nov))
    for name, extra in (("PUP", ["PUP"]), ("PUP2", ["PUP2"]), ("PUP+PUP2", ["PUP", "PUP2"])):
        b, _, nf, _ = run_split(cp5 + extra, P, lam, V); np.save(D / f"glm_r17_{name.replace('+', '_')}_val_bits.npy", b)
        res[name] = dict(gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"),
                         gain_novel=per_word(b0, nov)[0] - per_word(b, nov)[0], ci95_novel=boot_diff(b, b0, nov, "X"), features=nf)
        print(name, json.dumps(res[name]), flush=True)
    ok = [k for k in ("PUP", "PUP2", "PUP+PUP2") if res[k]["ci95"][0] > 0]
    res["banked"] = max(ok, key=lambda k: res[k]["gain"]) if ok else None; print("banked", res["banked"])
    json.dump(res, open(R / "reports/glm_round17.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round18"]:
    # registered 2026-12-14: LW / LWM / both added to CP5; selection on val HALF A only; best arm with CI > 0 is banked
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "LW", "LWM"]: lam[g] = 1e-4
    cp5 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
    b0 = np.load(D / "glm_cp5_val_bits.npy"); e = stream(P["val"]); S = e[0]
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    lastw = [(a, n, "X", pi) for a, n, c, pi in spA if S[a + n - 1] == "\n"]
    res = dict(base_halfA=per_word(b0, spA)[0], n_halfA=len(spA), n_linefinal=len(lastw))
    for name, extra in (("CP5_rerun", []), ("LW", ["LW"]), ("LWM", ["LWM"]), ("LW+LWM", ["LW", "LWM"])):   # rerun: stream() changed
        b, _, nf, _ = run_split(cp5 + extra, P, lam, V); np.save(D / f"glm_r18_{name.replace('+', '_')}_val_bits.npy", b)
        res[name] = dict(gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"),
                         gain_linefinal=per_word(b0, lastw)[0] - per_word(b, lastw)[0], features=nf)
        print(name, json.dumps(res[name]), flush=True)
    ok = [k for k in ("LW", "LWM", "LW+LWM") if res[k]["ci95"][0] > 0]
    res["banked"] = max(ok, key=lambda k: res[k]["gain"]) if ok else None; print("banked", res["banked"])
    json.dump(res, open(R / "reports/glm_round18.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round18p"]:
    # placebo for round 18 (2026-12-14, registered before running): LW+LWM with previous-line lengths from random other pages (LW_PLACEBO=seed)
    assert LW_PLACEBO is not None
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "LW", "LWM"]: lam[g] = 1e-4
    cp5 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
    b0 = np.load(D / "glm_cp5_val_bits.npy"); e = stream(P["val"]); S = e[0]
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    b, _, nf, _ = run_split(cp5 + ["LW", "LWM"], P, lam, V)
    res = dict(seed=LW_PLACEBO, gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X")); print("placebo", json.dumps(res), flush=True)
    if os.environ.get("LW_PLACEBO_STRAT"):
        for k in ("train", "val"):
            hp = [_HDR.get(f) for f, _ in P[k]]; res[f"singleton_pages_{k}"] = sum(1 for h in hp if hp.count(h) == 1)
    json.dump(res, open(R / ("reports/glm_round18_placebo_strat.json" if os.environ.get("LW_PLACEBO_STRAT") else "reports/glm_round18_placebo.json"), "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["checkpoint6"]:
    # registered 2026-12-14 (NOTES): pile = CP5 + PU3 + PUL3 + LW + LWM, one joint val fit. Half-A check reported; GO/NO-GO on val HALF B
    # (gain over CP5 >= 0.02 bits/word with page-bootstrap CI > 0). If go: TEST once vs CP5, big4, and the CP6-into-big4 mix (weight fit on val half A).
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]: lam[g] = 1e-4
    cp5 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA"]
    groups = cp5 + ["PU3", "PUL3", "LW", "LWM"]
    gv5 = np.load(D / "glm_cp5_val_bits.npy"); bv, ev_, _, _ = run_split(groups, P, lam, V, ev="val"); np.save(D / "glm_cp6_val_bits.npy", bv)
    spA = [s_ for s_ in ev_[2] if s_[3] % 2 == 0]; spB = [s_ for s_ in ev_[2] if s_[3] % 2 == 1]
    X = lambda sp: [(a, n, "X", pi) for a, n, c, pi in sp]
    res = dict(groups=groups, lam=lam, halfA=dict(gain=per_word(gv5, spA)[0] - per_word(bv, spA)[0], ci95=boot_diff(bv, gv5, X(spA), "X")))
    print("half A (selection half) gain", json.dumps(res["halfA"]), flush=True)
    res["halfB"] = dict(gain=per_word(gv5, spB)[0] - per_word(bv, spB)[0], ci95=boot_diff(bv, gv5, X(spB), "X"), n=len(spB))
    for nm, f in (("PU3+PUL3", "glm_r16_PU3_PUL3_val_bits.npy"), ("LW+LWM", "glm_r18_LW_LWM_val_bits.npy")):   # descriptive: members' own half-B gains
        bm = np.load(D / f); res["halfB"]["member_" + nm] = dict(gain=per_word(gv5, spB)[0] - per_word(bm, spB)[0], ci95=boot_diff(bm, gv5, X(spB), "X"))
    res["go"] = bool(res["halfB"]["gain"] >= 0.02 and res["halfB"]["ci95"][0] > 0); print("half B", json.dumps(res["halfB"]), "GO" if res["go"] else "NO-GO", flush=True)
    if res["go"]:
        b, e, _, _ = run_split(groups, P, lam, V, ev="test"); np.save(D / "glm_cp6_test_bits.npy", b); gt5 = np.load(D / "glm_cp5_test_bits.npy")
        spt = X(e[2])
        res["test_gain"] = dict(gain=per_word(gt5, e[2])[0] - per_word(b, e[2])[0], ci95=boot_diff(b, gt5, spt, "X")); print("test gain over CP5", json.dumps(res["test_gain"]), flush=True)
        r1 = compare(b, np.load(D / "glm_tf_test.npy"), e[2]); r2 = compare(b, np.load(D / "glm_floor_big4_test.npy"), e[2])
        tv = np.load(D / "glm_floor_big4_val.npy"); tt = np.load(D / "glm_floor_big4_test.npy")
        mA = np.zeros(len(tv), bool)
        for a_, n_, c_, pi_ in spA: mA[a_:a_ + n_] = True
        mix = lambda a, tf, g: -np.log2(a * 2.0 ** -tf + (1 - a) * 2.0 ** -g); ok = ~np.isnan(tv) & mA; grid = np.linspace(0, 1, 21)
        a = float(grid[int(np.argmin([np.mean(mix(x, tv[ok], bv[ok])) for x in grid]))]); mt = mix(a, np.nan_to_num(tt), b); mt[np.isnan(tt)] = np.nan
        r3 = compare(b, mt, e[2]); res.update(single=r1, big4=r2, mix=dict(a=a, floor_bpw=r3["tf_bpw"], gap=r3["gap_bpw"], gap_ci95=r3["gap_ci95"]))
        for k, r in (("single", r1), ("big4", r2), ("mix", r3)): print("vs", k, json.dumps({x: r[x] for x in ("glm_bpw", "tf_bpw", "gap_bpw", "gap_ci95")}), flush=True)
        floor = min(r2["tf_bpw"], r3["tf_bpw"]); res["floor_bpw"] = floor; res["unaccounted_bpw"] = r1["glm_bpw"] - floor
        import subprocess, datetime
        h = dict(date=datetime.date.today().isoformat(), commit=subprocess.run(["git", "-C", str(R), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
                 groups="+".join(groups), named_bpw=r1["glm_bpw"], tf_bpw=r1["tf_bpw"], gap_bpw=r1["gap_bpw"], gap_ci95=r1["gap_ci95"], words=r1["words"],
                 floor_strong_bpw=r2["tf_bpw"], gap_strong_bpw=r2["gap_bpw"], gap_strong_ci95=r2["gap_ci95"], floor_mix_bpw=r3["tf_bpw"], gap_mix_bpw=r3["gap_bpw"], gap_mix_ci95=r3["gap_ci95"], checkpoint=6)
        open(R / "reports/entropy_history.jsonl", "a").write(json.dumps(h) + "\n")
    json.dump(res, open(R / "reports/glm_checkpoint6.json", "w"), indent=1, default=float)

if __name__ == "__main__" and sys.argv[1:2] == ["round19"]:
    # registered 2026-12-14: PALT added to CP6; selection on val HALF A only (second pile); banked if CI > 0
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM", "PALT", "PALT-cs", "PALT-kt"]: lam[g] = 1e-4   # fix 2026-12-14: keys are named PALT-cs/-kt; "PALT" alone fell through to lam["*"] = 1e-5
    cp6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
    b0 = np.load(D / "glm_cp6_val_bits.npy"); e = stream(P["val"]); S = e[0]
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    nov = []; seen = set(); pp = None
    for a, n, c, pi in e[2]:
        if pi != pp: seen = set(); pp = pi
        w = S[a:a + n - 1]
        if pi % 2 == 0 and c == "L" and w not in seen: nov.append((a, n, "X", pi))
        seen.add(w)
    res = dict(base_halfA=per_word(b0, spA)[0], n_halfA=len(spA))
    for name, extra in ((("PALT", ["PALT"]),) if "--lamfix" in sys.argv else (("CP6_rerun", []), ("PALT", ["PALT"]))):
        b, _, nf, _ = run_split(cp6 + extra, P, lam, V); np.save(D / f"glm_r19_{name}{'_lamfix' if '--lamfix' in sys.argv else ''}_val_bits.npy", b)
        res[name] = dict(gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"),
                         gain_novel=per_word(b0, nov)[0] - per_word(b, nov)[0], features=nf)
        print(name, json.dumps(res[name]), flush=True)
    res["banked"] = "PALT" if res["PALT"]["ci95"][0] > 0 else None; print("banked", res["banked"])
    json.dump(res, open(R / ("reports/glm_round19_lamfix.json" if "--lamfix" in sys.argv else "reports/glm_round19.json"), "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round20"]:
    # registered 2026-12-14: XALT added to CP6; selection on val HALF A only (pile 2); banked if CI > 0
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM", "XALT-cs", "XALT-kt"]: lam[g] = 1e-4
    cp6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
    b0 = np.load(D / "glm_cp6_val_bits.npy"); e = stream(P["val"])
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    b, _, nf, _ = run_split(cp6 + ["XALT"], P, lam, V); np.save(D / "glm_r20_XALT_val_bits.npy", b); bt, sptr = run_split.last_train if hasattr(run_split, "last_train") else (None, None)
    res = dict(gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"), features=nf)
    if bt is not None: res["train_bpw"] = per_word(bt, sptr)[0]; res["train_bpw_cp6"] = 9.623347282409668   # from reports/glm_fitcheck.json
    res["banked"] = "XALT" if res["ci95"][0] > 0 else None; print("XALT", json.dumps(res), flush=True)
    json.dump(res, open(R / "reports/glm_round20.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round21"]:
    # registered 2026-12-14: GATE (count-cache weights x cache strength) on CP6; selection on val HALF A only (pile 2); banked if CI > 0
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]: lam[g] = 1e-4
    cp6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
    b0 = np.load(D / "glm_cp6_val_bits.npy"); e = stream(P["val"])
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    res = {}
    for name, extra in (("CP6_rerun", []), ("GATE", ["GATE"])):   # rerun: cw size changed 4 -> 16 (unused slots stay 0)
        b, _, nf, _ = run_split(cp6 + extra, P, lam, V); np.save(D / f"glm_r21_{name}_val_bits.npy", b)
        res[name] = dict(gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"), features=nf)
        if hasattr(run_split, "last_train"): res[name]["train_bpw"] = per_word(*run_split.last_train)[0] if False else per_word(run_split.last_train[0], run_split.last_train[1])[0]
        print(name, json.dumps(res[name]), flush=True)
    res["banked"] = "GATE" if res["GATE"]["ci95"][0] > 0 else None; print("banked", res["banked"])
    json.dump(res, open(R / "reports/glm_round21.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round22"]:
    # registered 2026-12-14: XT (within-line trigger pairs, cross-fitted) on CP6; selection on val HALF A only (pile 2); banked if CI > 0
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]: lam[g] = 1e-4
    cp6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
    b0 = np.load(D / "glm_cp6_val_bits.npy"); e = stream(P["val"])
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    b, _, nf, _ = run_split(cp6 + ["XT"], P, lam, V); np.save(D / "glm_r22_XT_val_bits.npy", b)
    res = dict(gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"), features=nf)
    if hasattr(run_split, "last_train"): res["train_bpw"] = per_word(run_split.last_train[0], run_split.last_train[1])[0]; res["train_bpw_cp6"] = 9.623347282409668
    res["banked"] = "XT" if res["ci95"][0] > 0 else None; print("XT", json.dumps(res), flush=True)
    json.dump(res, open(R / "reports/glm_round22.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round23"]:
    # registered 2026-12-14: PRUNE (drop sets that cost nothing alone in the grammar removal tests); selection on val HALF A (pile 2)
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]: lam[g] = 1e-4
    cp6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
    b0 = np.load(D / "glm_cp6_val_bits.npy"); e = stream(P["val"])
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    res = {}
    for name, drop in (("PRUNE3", ["LEN", "IDX", "XS"]), ("PRUNE5", ["LEN", "IDX", "XS", "PC", "LC"])):
        b, _, nf, _ = run_split([g for g in cp6 if g not in drop], P, lam, V); np.save(D / f"glm_r23_{name}_val_bits.npy", b)
        res[name] = dict(drop=drop, gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"), features=nf)
        if hasattr(run_split, "last_train"): res[name]["train_bpw"] = per_word(run_split.last_train[0], run_split.last_train[1])[0]; res[name]["train_bpw_cp6"] = 9.623347282409668
        print(name, json.dumps(res[name]), flush=True)
    res["banked"] = [k for k in ("PRUNE3", "PRUNE5") if res[k]["ci95"][0] > 0]; print("banked", res["banked"])
    json.dump(res, open(R / "reports/glm_round23.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round26"]:
    # registered 2026-12-16: XLG (gap-start word <- the row above's gap-start onset) on CP6+XLF; half A (pile 2)
    _GW.update(_gap_words()); P = load()   # gap positions are only loaded on request; only GAP/XLG read them, so CP6+XLF keys are unchanged
    P = P; V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM", "XLF", "XLG"]: lam[g] = 1e-4
    cp6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
    b0 = np.load(D / "glm_r25_XLF_val_bits.npy"); e = stream(P["val"]); fv = e[1]
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]
    spG = [s_ for s_ in spA if fv[s_[0]][9] and fv[s_[0]][14]]
    b, _, nf, _ = run_split(cp6 + ["XLF", "XLG"], P, lam, V); np.save(D / "glm_r26_XLG_val_bits.npy", b)
    res = dict(base="CP6+XLF", gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"), features=nf,
               gain_gapstart=per_word(b0, spG)[0] - per_word(b, spG)[0] if spG else None, n_gapstart=len(spG))
    res["banked"] = "XLG" if res["ci95"][0] > 0 else None; print("XLG", json.dumps(res), flush=True)
    json.dump(res, open(R / "reports/glm_round26.json", "w"), indent=1)

if __name__ == "__main__" and sys.argv[1:2] == ["round25"]:
    # registered 2026-12-14: XLF (opening of the previous continuation line -> this line's first word) on CP6; half A (pile 2)
    P = load(); V = sorted(set(stream(P["train"])[0] + stream(P["val"])[0] + stream(P["test"])[0]))
    lam = json.load(open(D / "out_glm_bundle10.json"))["lam"]
    for g in ["PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM", "XLF"]: lam[g] = 1e-4
    cp6 = ["NG", "IDX", "XW", "LP", "LEN", "DIA", "XP", "PC", "RC", "DIA2", "XS", "XB", "XWD", "XW3", "LEN2", "LENP", "LC", "PU1", "PU2", "PUL1", "PUL2", "XG", "XWA", "PU3", "PUL3", "LW", "LWM"]
    b0 = np.load(D / "glm_cp6_val_bits.npy"); e = stream(P["val"])
    spA = [s_ for s_ in e[2] if s_[3] % 2 == 0]; spAX = [(a, n, "X", pi) for a, n, c, pi in spA]; spC = [s_ for s_ in spA if s_[2] == "C"]
    b, _, nf, _ = run_split(cp6 + ["XLF"], P, lam, V); np.save(D / "glm_r25_XLF_val_bits.npy", b)
    res = dict(gain=per_word(b0, spA)[0] - per_word(b, spA)[0], ci95=boot_diff(b, b0, spAX, "X"), features=nf,
               gain_contfirst=per_word(b0, spC)[0] - per_word(b, spC)[0], n_contfirst=len(spC))
    if hasattr(run_split, "last_train"): res["train_bpw"] = per_word(run_split.last_train[0], run_split.last_train[1])[0]; res["train_bpw_cp6"] = 9.623347282409668
    res["banked"] = "XLF" if res["ci95"][0] > 0 else None; print("XLF", json.dumps(res), flush=True)
    json.dump(res, open(R / "reports/glm_round25.json", "w"), indent=1)
