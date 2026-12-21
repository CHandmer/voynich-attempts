"""Grammar tab (Casey 2026-12-14): read concrete rules out of the fitted CP6 model (data/glm_cp6_model.pt, from grammar_fit.py).
Weights only PICK candidate (context, glyph) pairs; each rule is then stated as countable rates on train and checked on val:
observed P(glyph | context) vs the expected rate from a simpler context (same position bucket and previous glyph; for glyph n-grams,
the context one glyph shorter). Output reports/grammar_rules.json. Descriptive; nothing here is a scoreboard claim."""
import sys, json, math, pathlib, numpy as np, torch
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
M = torch.load(R / "data/glm_cp6_model.pt", weights_only=False); V = M["V"]; ix = {c: i for i, c in enumerate(V)}; W = M["emb"].numpy(); W = W - W.mean(1, keepdims=True)
CP6 = M["groups"]; P = G.load()
DIAL = {0: "Currier A", 1: "Currier B", 2: "unlabelled-dialect"}
def gl(c): return "the word ends" if c == " " else "the line ends" if c == "\n" else f"‹{c}›"
def nth(i): return ["first", "second", "third", "fourth", "fifth", "sixth", "7th+"][min(i, 6)]
def where(k):
    g = k[0]
    if g == "NG": x = k[1]; return "at the start of a word" if x == "^" else f"in a word beginning ‹{x[1:]}›" if x[0] == "^" else f"after ‹{x}› inside a word"
    if g == "IDX": return f"for the {nth(k[1])} glyph of a word" + ("" if k[2] == "^" else f", after ‹{k[2]}›")
    if g == "XW": return f"in the first word of a line, for its {nth(k[1])} glyph"
    if g in ("XW1", "XW2", "XW3"):
        full = len(k[2]) < {"XW1": 1, "XW2": 2, "XW3": 3}[g]
        return (f"when the previous word is ‹{k[2]}›" if full else f"when the previous word ends in ‹-{k[2]}›") + f", for this word's {nth(k[1])} glyph"
    if g == "XP": return f"when the previous word begins ‹{k[2]}-›, for this word's {nth(k[1])} glyph"
    if g == "XWD": return f"in {DIAL[k[3]]} text, when the previous word ends in ‹-{k[2]}›, for this word's {nth(k[1])} glyph"
    if g == "XG": return f"when the previous word contains ‹{k[1]}›, for this word's {nth(k[2])} glyph"
    if g == "XWA": return f"from the fourth glyph on, after ‹{k[2]}›, when the previous word ended ‹-{k[1]}›" if k[1] != "|" else f"from the fourth glyph on, after ‹{k[2]}›, in a line-first word"
    if g == "XS": return f"for this word's {nth(k[1])} glyph, after ‹{k[3]}›, when the previous word " + ("had already ended at this position" if k[2] == "#" else f"had ‹{k[2]}› at this position")
    if g == "XSM": return f"for this word's {nth(k[1])} glyph, when the word so far " + ("copies the start of the previous word" if k[2] else "differs from the previous word's start")
    if g == "LENP": return f"when the previous word was {k[1]}{'+' if k[1] == 8 else ''} glyph{'s' if k[1] != 1 else ''} long, " + (f"for this word's first glyph" if k[2] == 0 else f"after {k[2]}{'+' if k[2] == 8 else ''} glyph{'s' if k[2] != 1 else ''} of this word")
    if g == "LP": return f"in the {nth(k[1]).replace('7th+', '')} word of a {'paragraph-first' if k[2] else 'non-first'} line{', at the word start' if k[3] == 0 else ', inside the word'}".replace("fourth word", "fourth-or-later word")
    if g == "LEN": return f"{5 * k[1]}–{5 * k[1] + 4} characters into a line{', inside a word' if k[2] else ', at a word start'}"
    if g == "LEN2": return f"{10 * k[1]}–{10 * k[1] + 9} characters into a line, after ‹{k[2]}›"
    if g in ("LW", "LWM"):
        ref = "the previous line's length" if g == "LW" else "the longest line so far on the page"
        if k[1] == "none": return f"on a page's first line (no {ref.split(' so far')[0]} yet)"
        b = k[1]; return f"when the line is {('28 or more characters short of' if b == -10 else f'{-3 * b - 2}–{-3 * b} characters short of') if b < 0 else ('0–2 characters past' if b == 0 else f'{3 * b}+ characters past')} {ref}" + ("" if k[2] else ", at a word start")
    if g == "DIA": return f"in {DIAL[k[1]]} text, after ‹{k[2]}›".replace("after ‹^›", "at a word start")
    if g == "DIA2": return f"in {DIAL[k[1]]} text, after ‹{k[2]}›".replace("‹^", "word-initial ‹")
    return str(k)
_where = where
def where(k): return _where(k).replace("after ‹^›", "at a word start")
def base_of(k, rec):
    if k[0] == "NG": x = k[1]; return ("NG", x[1:]) if len(x) > 1 else ("POS", min(len(rec[0]), 2))
    return ("B", min(len(rec[0]), 2), ("^" + rec[0])[-1])
def tally(pages):
    text, feats, _ = G.stream(pages); kc = defaultdict(Counter); bc = defaultdict(Counter); fire = []
    for t, (c, rec) in enumerate(zip(text, feats)):
        ks = G.keys(rec, CP6); p = "^" + rec[0]
        bc[("POS", min(len(rec[0]), 2))][c] += 1; bc[("B", min(len(rec[0]), 2), p[-1])][c] += 1
        for n in range(0, 5):
            if n <= len(p): bc[("NG", p[len(p) - n:] if n else "")][c] += 1
        for k in ks:
            if k in M["fid"]: kc[k][c] += 1; fire.append((k, base_of(k, rec)))
    exp = defaultdict(Counter)
    for k, b in fire: exp[k][b] += 1
    return kc, bc, exp
def rate(kc, bc, exp, k, c):
    n = sum(kc[k].values()); o = kc[k][c]
    e = sum(m * bc[b][c] / max(1, sum(bc[b].values())) for b, m in exp[k].items())   # expected COUNT
    return n, o, e
tr, va = tally(P["train"]), tally(P["val"]); print("tallied", flush=True)
UNIT = {"XW1": "XW", "XW2": "XW", "XSM": "XS", "LWM": "LW"}
cand = defaultdict(list)
for k, j in M["fid"].items():
    u = UNIT.get(k[0], k[0])
    if u not in ("NG", "IDX", "XW", "XW3", "XP", "XWD", "XG", "XWA", "XS", "LENP", "LP", "LEN", "LEN2", "LW", "DIA", "DIA2"): continue
    n = sum(tr[0][k].values())
    if n < 40: continue
    for c, ci in ix.items():
        w = float(W[j, ci]); n_, o, e = rate(*tr, k, c)
        if e <= 0 or o == 0 and e * n < 20: continue
        po, pe = o / n, e / n
        if abs(math.log(max(po, 0.5 / n) / pe)) < math.log(1.3): continue
        if w > 0.2 and po > pe and o >= 15: s = o * math.log2(po / pe)
        elif w < -0.2 and po < pe / 2 and e >= 20: s = e * math.log2(pe / max(po, 0.5 / n))
        else: continue
        cand[u].append((s, k, c, w, n, o, e))
out = {}
for u, L in cand.items():
    L.sort(key=lambda x: -x[0]); rows = []; seen = set()
    for s, k, c, w, n, o, e in L:
        if (k, c) in seen: continue
        vn, vo, ve = rate(*va, k, c)
        r_tr = max(o, 0.5) / e; r_va = max(vo, 0.5) / ve if vn and ve else None
        rows.append(dict(rule=f"{where(k)[0].upper() + where(k)[1:]}: {gl(c)} {'more' if r_tr > 1 else 'less'} often", key=[str(x) for x in k], glyph=c, weight=round(w, 2),
                         n=n, rate=round(o / n, 3), expected=round(e / n, 3), ratio=round(r_tr, 2), val_n=vn, val_rate=round(vo / vn, 3) if vn else None,
                         val_expected=round(ve / vn, 3) if vn else None, val_ratio=round(r_va, 2) if r_va else None,
                         holds=bool(vn >= 15 and r_va is not None and (r_va > 1) == (r_tr > 1) and abs(math.log(r_va)) > 0.25 * abs(math.log(r_tr))), bits=round(s, 1)))
        seen.add((k, c))
        if len(rows) >= (12 if u == "NG" else 6): break
    out[u] = rows
json.dump(out, open(R / "reports/grammar_rules.json", "w"), indent=1, ensure_ascii=False)
for u, rows in out.items(): print(u, len(rows), "|", rows[0]["rule"], rows[0]["rate"], rows[0]["expected"], rows[0]["val_ratio"])
