"""Pre-registered (NOTES_pending 2026-11-23, Casey "get all the bits out"): information ledger.
Online code length from empty for a page-ordered text: layout (words per line, paragraph flag) + words under a mixture of experts.
-> data/out_info_ledger.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
UN = ["cth", "ckh", "cph", "cfh", "ch", "sh"]
def units(w):
    out, i = [], 0
    while i < len(w):
        for u in UN:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return out
LOG2 = math.log2
# ---------------- experts ----------------
class Spell:
    """online Witten-Bell over glyph units, order o; proper over strings (end symbol)."""
    def __init__(self, o): self.o = o; self.C = collections.defaultdict(collections.Counter); self.A = set(["</w>"])
    def _seq(self, w): return ["<w>"] * (self.o - 1) + units(w) + ["</w>"]
    def p(self, w):
        s = self._seq(w); lp = 0.0; V = len(self.A) + 50   # +50: room for unseen symbols
        for i in range(self.o - 1, len(s)):
            pr = 1.0 / V
            for n in range(self.o):
                t = self.C.get(tuple(s[i - n:i]))
                if not t: break
                N = sum(t.values()); T = len(t); pr = (t[s[i]] + T * pr) / (N + T)
            lp += LOG2(pr)
        return 2.0 ** lp
    def update(self, w):
        s = self._seq(w)
        for i in range(self.o - 1, len(s)):
            self.A.add(s[i])
            for n in range(self.o): self.C[tuple(s[i - n:i])][s[i]] += 1
class PY:
    """absolute-discount Pitman-Yor cache (one table per type) over a base probability."""
    def __init__(self, d, th): self.d, self.th = d, th; self.c = collections.Counter(); self.n = 0
    def p(self, w, base): T = len(self.c); return (max(self.c[w] - self.d, 0) + (self.th + self.d * T) * base) / (self.n + self.th)
    def update(self, w): self.c[w] += 1; self.n += 1
class CtxPY:
    def __init__(self, d=0.5, th=2.0): self.m = {}; self.d, self.th = d, th
    def p(self, k, w, base):
        c = self.m.get(k); return base if c is None else c.p(w, base)
    def update(self, k, w):
        if k not in self.m: self.m[k] = PY(self.d, self.th)
        self.m[k].update(w)
class Var:
    """one-edit variants of seen words, weight c_v/N, each v spreading 1/M(v) over its one-edit strings."""
    def __init__(self): self.c = collections.Counter(); self.N = 0; self.alpha = set()
    def p(self, w):
        if not self.N: return 0.0
        A = sorted(self.alpha); cand = set()
        for i in range(len(w)):
            cand.add(w[:i] + w[i + 1:])                                   # w = v with an insertion -> v = w minus a char
            for a in A:
                if a != w[i]: cand.add(w[:i] + a + w[i + 1:])
        for i in range(len(w) + 1):
            for a in A: cand.add(w[:i] + a + w[i:])                       # w = v with a deletion
        cand.discard(w); K = len(self.alpha); s = 0.0
        for v in cand:
            cv = self.c.get(v)
            if cv: L = len(v); s += cv / self.N / (L * (K - 1) + (L + 1) * K + L)
        return s
    def update(self, w): self.c[w] += 1; self.N += 1; self.alpha.update(w)
# ---------------- coder ----------------
ALL = ["VAR", "POS", "PAGE", "SECT", "PREV"]
def code(pages, experts, spell_order=5, cache=True, share=0.01, strata_from=None):
    """pages: list of (pid, sect, [(words, para_start, stratum)]). Returns dict of bits."""
    S = Spell(spell_order); G = PY(0.6, 20.0); V = Var(); POS = CtxPY(); PAGE = CtxPY(); SECT = CtxPY(); PRV = CtxPY(); SUF = CtxPY()
    names = (["BASE"] + [e for e in experts]); K = len(names); wt = np.ones(K) / K
    Lc = collections.defaultdict(collections.Counter); Pc = collections.defaultdict(collections.Counter)
    bits = collections.Counter(); nword = collections.Counter(); prevL = 0
    for pid, sect, lines in pages:
        prev = "<page>"
        for li, (ws, ps, st) in enumerate(lines):
            # layout: paragraph flag, then line length in words
            kp = (min(prevL, 12), li == 0); cp = Pc[kp]; bits["layout"] -= LOG2((cp[ps] + 0.5) / (sum(cp.values()) + 1.0)); cp[ps] += 1
            kl = (min(prevL, 20), ps); cl = Lc[kl]; L = len(ws); bits["layout"] -= LOG2((cl[L] + 0.05) / (sum(cl.values()) + 0.05 * 40)); cl[L] += 1; prevL = L
            for i, w in enumerate(ws):
                ps_ = S.p(w); base = G.p(w, ps_) if cache else ps_
                pr = {"BASE": base}
                pos = ("s" if i == 0 else "e" if i == L - 1 else "m", ps and i == 0)
                if "VAR" in experts: pr["VAR"] = V.p(w)
                if "POS" in experts: pr["POS"] = POS.p(pos, w, base)
                if "PAGE" in experts: pr["PAGE"] = PAGE.p(pid, w, base)
                if "SECT" in experts: pr["SECT"] = SECT.p(sect, w, base)
                if "PREV" in experts: pr["PREV"] = 0.5 * PRV.p(prev, w, base) + 0.5 * SUF.p(prev[-2:], w, base)
                pv = np.array([pr[n] for n in names]); pm = float(wt @ pv)
                b = -LOG2(max(pm, 1e-300)); bits[st] += b; nword[st] += 1
                post = wt * pv; post = post / post.sum() if post.sum() > 0 else wt; wt = (1 - share) * post + share / K
                S.update(w); G.update(w); V.update(w); POS.update(pos, w); PAGE.update(pid, w); SECT.update(sect, w); PRV.update(prev, w); SUF.update(prev[-2:], w); prev = w
    return dict(bits=dict(bits), words=dict(nword), weights=dict(zip(names, wt.tolist())))
# ---------------- texts ----------------
def vms_pages(strata=("P",)):
    from vms.ivtff import parse
    pg = collections.OrderedDict()
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        t = l.ltype[:1]
        if t not in strata or "?" in l.text or "*" in l.text or not l.words: continue
        sect = f"{l.props.get('L', '?')}|{l.props.get('H', '?')}"
        pg.setdefault(l.page, [sect, []])[1].append((list(l.words), bool(getattr(l, "para_start", False)) and t == "P", t))
    return [(k, s, ls) for k, (s, ls) in pg.items()]
def shuffle_within(pages, seed=0):
    r = random.Random(seed); return [(p, s, [(r.sample(ws, len(ws)), ps, st) for ws, ps, st in ls]) for p, s, ls in pages]
def shuffle_lines(pages, seed=0):
    r = random.Random(seed); allL = [x for _, _, ls in pages for x in ls]; r.shuffle(allL); out, i = [], 0
    for p, s, ls in pages: out.append((p, s, allL[i:i + len(ls)])); i += len(ls)
    return out
def plain_pages(lines, per=29):
    return [(f"p{j}", "x", [(l, False, "P") for l in lines[j:j + per]]) for j in range(0, len(lines), per)]
def reference(name):
    import genre_wordorder as GW
    if name.startswith("wrap:"):
        from ivtff_parser import load_comparison_corpora
        C = load_comparison_corpora(min_tokens=20000); P = GW.wrap([C[name[5:]][1][:35000]], 0)
        return [(k, "x", [(l, False, "P") for l in v]) for k, v in P.items()]
    if name == "verse:Maerlant":
        import verse_lines as VL; return plain_pages(VL.lines_of(VL.SRC["Maerlant (dum)"], 35000), 40)
    if name == "gen:Timm":
        return plain_pages([l.split() for l in open(D / "timm_port/page_seed1_35k.txt") if not l.startswith("#") and l.strip()], 29)
    if name == "gen:Gemini":
        import p3_ruler as P3; P3.setup()
        sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF[1::2], P3.OBS, copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0, seed=42)
        return [(a, "x", [(l, False, "P") for l in ls if l]) for a, b, ls in sp]
def get(name):
    if name == "VMS": return vms_pages()
    if name == "VMS shuffled within lines": return shuffle_within(vms_pages())
    if name == "VMS lines shuffled across pages": return shuffle_lines(vms_pages())
    if name == "VMS all strata": return vms_pages(("P", "L", "R", "C"))
    return reference(name)
RUNGS = [("B0 glyph unigram", dict(experts=[], spell_order=1, cache=False)), ("+ glyph grammar", dict(experts=[], spell_order=5, cache=False)),
         ("+ word cache (base)", dict(experts=[], spell_order=5, cache=True))]
RUNGS += [(f"first-in {e}", dict(experts=[e])) for e in ALL] + [("FULL", dict(experts=ALL))] + [(f"last-in {e}", dict(experts=[x for x in ALL if x != e])) for e in ALL]
def job(a):
    name, rung = a; kw = dict(RUNGS)[rung]; pages = get(name); return name, rung, code(pages, **kw)

# ---------------- v2 ----------------
ALL2 = ["SPELL5", "VAR", "POS", "PAGE", "SECT", "PREV"]
def code2(pages, experts, base_order=3, reuse=True, share=0.01, dg=0.6, tg=20.0, dc=0.5, tc=2.0, b0=False):
    S3 = Spell(1 if b0 else base_order); S5 = Spell(5); G = PY(dg, tg); V = Var()
    POS, PAGE, SECT, PRV, SUF = (CtxPY(dc, tc) for _ in range(5))
    names = ["SPELL3"] + (["CACHE"] if reuse else []) + list(experts); K = len(names); W = {}
    Lc = collections.defaultdict(collections.Counter); Pc = collections.defaultdict(collections.Counter)
    bits = collections.Counter(); nword = collections.Counter(); prevL = 0
    for pid, sect, lines in pages:
        prev = "<page>"
        for li, (ws, ps, st) in enumerate(lines):
            kp = (min(prevL, 12), li == 0); cp = Pc[kp]; bits["layout"] -= LOG2((cp[ps] + 0.5) / (sum(cp.values()) + 1.0)); cp[ps] += 1
            kl = (min(prevL, 20), ps); cl = Lc[kl]; L = len(ws); bits["layout"] -= LOG2((cl[L] + 0.05) / (sum(cl.values()) + 0.05 * 40)); cl[L] += 1; prevL = L
            for i, w in enumerate(ws):
                p3 = S3.p(w); cache = G.p(w, p3); base = cache if reuse else p3
                pos = ("s" if i == 0 else "e" if i == L - 1 else "m", ps and i == 0)
                pr = {"SPELL3": p3, "CACHE": cache}
                if "SPELL5" in experts: pr["SPELL5"] = S5.p(w)
                if "VAR" in experts: pr["VAR"] = V.p(w)
                if "POS" in experts: pr["POS"] = POS.p(pos, w, base)
                if "PAGE" in experts: pr["PAGE"] = PAGE.p(pid, w, base)
                if "SECT" in experts: pr["SECT"] = SECT.p(sect, w, base)
                if "PREV" in experts: pr["PREV"] = 0.5 * PRV.p(prev, w, base) + 0.5 * SUF.p(prev[-2:], w, base)
                wt = W.get(pos)
                if wt is None: wt = np.ones(K) / K
                pv = np.array([pr[n] for n in names]); pm = float(wt @ pv)
                bits[st] -= LOG2(max(pm, 1e-300)); nword[st] += 1
                post = wt * pv; post = post / post.sum() if post.sum() > 0 else wt; W[pos] = (1 - share) * post + share / K
                S3.update(w); S5.update(w); G.update(w); V.update(w); POS.update(pos, w); PAGE.update(pid, w); SECT.update(sect, w); PRV.update(prev, w); SUF.update(prev[-2:], w); prev = w
    return dict(bits=dict(bits), words=dict(nword), weights={str(k): dict(zip(names, v.tolist())) for k, v in W.items()})
RUNGS2 = [("B0 glyph unigram", dict(experts=[], reuse=False, b0=True)), ("+ glyph grammar (order 3)", dict(experts=[], reuse=False)), ("+ word reuse (base)", dict(experts=[]))]
RUNGS2 += [(f"first-in {e}", dict(experts=[e])) for e in ALL2] + [("FULL", dict(experts=ALL2))] + [(f"last-in {e}", dict(experts=[x for x in ALL2 if x != e])) for e in ALL2]
def job2(a):
    name, rung, hp = a; kw = dict(dict(RUNGS2)[rung]); kw.update(hp); return name, rung, code2(get(name), **kw)
def tune_job(a):
    dg, tg, dc, tc = a; r = code2(get("wrap:bible:Latin"), ALL2, dg=dg, tg=tg, dc=dc, tc=tc); return a, sum(r["bits"].values())
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "v2":
    import itertools
    hpf = D / "out_info_ledger_v2_hp.json"
    if not hpf.exists():
        grid = list(itertools.product((0.3, 0.5, 0.7, 0.9), (0.5, 2.0, 10.0), (0.3, 0.5, 0.7, 0.9), (0.5, 2.0, 10.0)))
        with ProcessPoolExecutor(4) as ex: tr = list(ex.map(tune_job, grid))
        best = min(tr, key=lambda t: t[1])[0]; json.dump(dict(best=dict(zip(("dg", "tg", "dc", "tc"), best)), grid=[[list(a), b] for a, b in tr]), open(hpf, "w"), indent=0)
    hp = json.load(open(hpf))["best"]; print("hyperparameters (chosen on Latin Bible):", hp, flush=True)
    texts = sys.argv[2].split(",")
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(job2, [(t, r, hp) for t in texts for r, _ in RUNGS2]))
    f = D / "out_info_ledger_v2.json"; out = json.load(open(f)) if f.exists() else {}
    tot = lambda x: sum(x["bits"].values())
    for t in texts:
        rows = {r: x for n, r, x in res if n == t}; out[t] = rows; full = rows["FULL"]; Wn = full["words"].get("P", 0)
        print(f"\n== {t}: words {Wn}  FULL {tot(full):,.0f} bits ({tot(full)/Wn:.2f}/word; layout {full['bits']['layout']:,.0f})")
        for r, _ in RUNGS2: print(f"  {r:28s} {tot(rows[r]):>10,.0f}  {tot(rows[r])/Wn:6.2f}/word")
    out["_hp"] = hp; json.dump(out, open(f, "w"), indent=1)
    sys.exit()

# ---------------- v3: glyph-level experts ----------------
class SpellX:
    """order-o Witten-Bell over units with a context prefix at word start; optional parent model for the lowest level."""
    def __init__(self, o=3, parent=None): self.o = o; self.C = collections.defaultdict(collections.Counter); self.A = set(["</w>"]); self.parent = parent
    def _seq(self, w, pre): return list(pre)[-(self.o - 1):] if len(pre) >= self.o - 1 else ["<w>"] * (self.o - 1 - len(pre)) + list(pre)
    def psym(self, h, c):
        pr = self.parent.psym(h, c) if self.parent is not None else 1.0 / (len(self.A) + 50)
        for n in range(self.o):
            t = self.C.get(tuple(h[len(h) - n:]) if n else ())
            if not t: break
            N = sum(t.values()); T = len(t); pr = (t[c] + T * pr) / (N + T)
        return pr
    def p(self, w, pre=()):
        s = self._seq(w, pre) + units(w) + ["</w>"]; lp = 0.0
        for i in range(self.o - 1, len(s)): lp += LOG2(self.psym(s[i - self.o + 1:i], s[i]))
        return 2.0 ** lp
    def update(self, w, pre=()):
        s = self._seq(w, pre) + units(w) + ["</w>"]
        for i in range(self.o - 1, len(s)):
            self.A.add(s[i])
            for n in range(self.o): self.C[tuple(s[i - n:i])][s[i]] += 1
ALL3 = ["XW", "LPS", "PGS"]
def _edit1(a, b):
    if a == b or abs(len(a) - len(b)) > 1: return False
    if len(a) == len(b): return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b): a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]: i += 1
    return a[i:] == b[i + 1:]
def line_cache(w, earlier, base, K=26):
    """within-line cache: each earlier word in the line gives half its weight to itself, half spread over its one-edit strings."""
    if not earlier: return base
    s = 0.0
    for v in earlier:
        if w == v: s += 0.5
        elif _edit1(w, v): L = len(v); s += 0.5 / (L * (K - 1) + (L + 1) * K + L)
    return 0.5 * s / len(earlier) + 0.5 * base
def code3(pages, extra, base_experts=ALL2, share=0.01, dg=0.6, tg=20.0, dc=0.5, tc=2.0, log=None, spell=None):
    S3 = spell() if spell else Spell(3); S5 = Spell(5); G = PY(dg, tg); V = Var(); POS, PAGE, SECT, PRV, SUF = (CtxPY(dc, tc) for _ in range(5))
    GX = SpellX(3); XW = SpellX(3); LPS = SpellX(3); PGS = None; XW3 = SpellX(4); END = ("END" in extra) or ("ENDC" in extra); ENDC = "ENDC" in extra; prevC = lineC = 0; Ec = collections.defaultdict(collections.Counter)
    ONS = "ONSET" in extra; Sf = collections.Counter(); Oc = collections.defaultdict(collections.Counter); OA = set()
    names = ["SPELL3", "CACHE"] + list(base_experts) + [e for e in extra if e not in ("END", "ENDC")]; K = len(names); W = {}
    Lc = collections.defaultdict(collections.Counter); Pc = collections.defaultdict(collections.Counter)
    bits = collections.Counter(); nword = collections.Counter(); prevL = 0; lay_st = collections.Counter()
    for pid, sect, lines in pages:
        prev = "<page>"; PGS = SpellX(3, parent=GX)
        for li, (ws, ps, st) in enumerate(lines):
            lay0 = bits["layout"]
            kp = (min(prevL, 12), li == 0); cp = Pc[kp]; bits["layout"] -= LOG2((cp[ps] + 0.5) / (sum(cp.values()) + 1.0)); cp[ps] += 1
            L = len(ws); prevLine = prevL; cnow = 0; prevC = lineC; lineC = sum(map(len, ws)) + L - 1   # lineC is used only by the next line
            if not END: kl = (min(prevL, 20), ps); cl = Lc[kl]; bits["layout"] -= LOG2((cl[L] + 0.05) / (sum(cl.values()) + 0.05 * 40)); cl[L] += 1
            prevL = L
            lay_st[st] += bits["layout"] - lay0
            for i, w in enumerate(ws):
                if END:   # code "w is the last word of the line" before w
                    b = max(-3, min(3, i + 1 - prevLine)); lu = units(ws[i - 1])[-1] if i else "<s>"; fl = (i == L - 1); pr_ = 0.5
                    cb = max(-8, min(8, (cnow - prevC) // 3)); ekeys = ((cb, ps), (cb, b, ps)) if ENDC else ((b,), (b, lu, ps))
                    for key in ekeys:
                        t = Ec[key]
                        if not t: break
                        N = sum(t.values()); T = len(t); pr_ = (t[fl] + T * pr_) / (N + T)
                    lb = -LOG2(pr_); bits["layout"] += lb; lay_st[st] += lb; 
                    for key in ekeys: Ec[key][fl] += 1
                    cnow += len(w) + (1 if i else 0)
                p3 = S3.p(w); cache = G.p(w, p3); base = cache
                pos = ("s" if i == 0 else "e" if i == L - 1 else "m", ps and i == 0)
                xw_pre = (["<b>"] + units(prev)[-1:]) if prev != "<page>" else ["<pg>"]; lp_pre = ["<w>", f"<{pos[0]}{int(pos[1])}>"]
                pr = {"SPELL3": p3, "CACHE": cache, "SPELL5": S5.p(w), "VAR": V.p(w), "POS": POS.p(pos, w, base), "PAGE": PAGE.p(pid, w, base),
                      "SECT": SECT.p(sect, w, base), "PREV": 0.5 * PRV.p(prev, w, base) + 0.5 * SUF.p(prev[-2:], w, base)}
                if "XW" in extra: pr["XW"] = XW.p(w, xw_pre)
                if "LPS" in extra: pr["LPS"] = LPS.p(w, lp_pre)
                if "PGS" in extra: pr["PGS"] = PGS.p(w)
                if "XW3" in extra: pr["XW3"] = XW3.p(w, (["<b>"] + units(prev)[-3:]) if prev != "<page>" else ["<pg>"])
                if "LINE" in extra: pr["LINE"] = line_cache(w, ws[:i], base)
                if ONS:
                    f = w[0]; pw = ws[i - 1] if i else "|"; k0 = ("o", pos); okeys = [k0, k0 + (pw[-1:],), k0 + (pw[-2:],), k0 + (pw[-3:],)]; pf = 1.0 / (len(OA) + 50)
                    for key in okeys:
                        t = Oc.get(key)
                        if not t: break
                        N = sum(t.values()); T = len(t); pf = (t[f] + T * pf) / (N + T)
                    Mf = (Sf[f] + (G.th + G.d * len(G.c)) * S3.first(f)) / (G.n + G.th); pr["ONSET"] = pf * base / Mf
                wt = W.get(pos)
                if wt is None: wt = np.ones(K) / K
                pv = np.array([pr[n] for n in names]); pm = float(wt @ pv)
                bits[st] -= LOG2(max(pm, 1e-300)); nword[st] += 1
                if log is not None and st == "T": log.append(dict(w=w, bits=-LOG2(max(pm, 1e-300)), pos=pos[0], pfirst=bool(pos[1]), line=li, page=pid, seen=G.c[w]))
                post = wt * pv; post = post / post.sum() if post.sum() > 0 else wt; W[pos] = (1 - share) * post + share / K
                if ONS:
                    for key in okeys: Oc[key][f] += 1
                    OA.add(f); c0 = G.c[w]; Sf[w[0]] += max(c0 + 1 - G.d, 0) - max(c0 - G.d, 0)
                S3.update(w); S5.update(w); G.update(w); V.update(w); POS.update(pos, w); PAGE.update(pid, w); SECT.update(sect, w); PRV.update(prev, w); SUF.update(prev[-2:], w)
                GX.update(w); XW.update(w, xw_pre); LPS.update(w, lp_pre); PGS.update(w)
                if "XW3" in extra: XW3.update(w, (["<b>"] + units(prev)[-3:]) if prev != "<page>" else ["<pg>"])
                prev = w
    return dict(bits=dict(bits), words=dict(nword), layout_by_status=dict(lay_st), weights={str(k): dict(zip(names, v.tolist())) for k, v in W.items()})
RUNGS3 = [("v2 FULL", [])] + [(f"first-in {e}", [e]) for e in ALL3] + [("v3 FULL", ALL3)] + [(f"last-in {e}", [x for x in ALL3 if x != e]) for e in ALL3]
def job3(a):
    name, rung, hp = a; return name, rung, code3(get(name), dict(RUNGS3)[rung], **hp)
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "v3":
    hp = json.load(open(D / "out_info_ledger_v2.json"))["_hp"]; texts = sys.argv[2].split(",")
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(job3, [(t, r, hp) for t in texts for r, _ in RUNGS3]))
    f = D / "out_info_ledger_v3.json"; out = json.load(open(f)) if f.exists() else {}
    tot = lambda x: sum(x["bits"].values())
    for t in texts:
        rows = {r: x for n, r, x in res if n == t}; out[t] = rows; Wn = rows["v3 FULL"]["words"].get("P", 0)
        print(f"\n== {t}")
        for r, _ in RUNGS3: print(f"  {r:16s} {tot(rows[r]):>10,.0f}  {tot(rows[r])/Wn:6.2f}/word")
    json.dump(out, open(f, "w"), indent=1); sys.exit()

if __name__ == "__main__":
    texts = sys.argv[1].split(",") if len(sys.argv) > 1 else ["VMS"]
    jobs = [(t, r) for t in texts for r, _ in RUNGS]
    with ProcessPoolExecutor(4) as ex: res = list(ex.map(job, jobs))
    out = json.load(open(D / "out_info_ledger.json")) if (D / "out_info_ledger.json").exists() else {}
    for t in texts:
        rows = {r: x for n, r, x in res if n == t}; out[t] = rows; full = rows["FULL"]; W = full["words"].get("P", 0)
        tot = lambda x: sum(x["bits"].values())
        print(f"\n== {t}: words {W}  FULL total {tot(full):,.0f} bits ({tot(full)/W:.2f}/word; layout {full['bits']['layout']:,.0f})")
        for r, _ in RUNGS: print(f"  {r:26s} {tot(rows[r]):>10,.0f}  {tot(rows[r])/W:6.2f}/word")
    json.dump(out, open(D / "out_info_ledger.json", "w"), indent=1)
