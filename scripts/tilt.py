"""Pre-registered (NOTES 2026-11-24): onset tilt of the whole mixture. code3 (T3, KN-4 + class-6 base) without VAR, with each expert's exact
first-character mass, and P(w) = Pmix(w) r(f) / sum_g Mmix(g) r(g), r(f) = P(f | pos, prev last char in line) / P(f | pos).
Unseen-symbol and empty-word mass go to a catch-all onset "?" with r = 1. -> data/out_tilt.json"""
import sys, json, pathlib, collections
import numpy as np
from concurrent.futures import ProcessPoolExecutor
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
import info_ledger as IL, spell_class as SC
from info_ledger import units, LOG2, Spell, PY, CtxPY, SpellX
hp = json.load(open(D / "out_info_ledger_v2.json"))["_hp"]

def spell_first(S):
    """Spell (units, order o): first-unit probabilities summed by first character."""
    V = len(S.A) + 50; ctxs = [tuple(["<w>"] * n) for n in range(S.o)]; out = collections.Counter()
    for u in S.A:
        pr = 1.0 / V
        for h in ctxs:
            t = S.C.get(h)
            if not t: break
            N = sum(t.values()); T = len(t); pr = (t[u] + T * pr) / (N + T)
        if u != "</w>": out[u[0]] += pr
    return out
def spellx_first(X, pre, alph):
    h = X._seq("", pre); out = collections.Counter()
    for u in alph:
        if u != "</w>": out[u[0]] += X.psym(h, u)
    return out
def mix_first(M, chars): return collections.Counter({c: M.first(c) for c in chars})
def py_mass(P, S, basem):
    """PY cache over a base with first-char mass basem; S = per-first-char discounted counts."""
    k = (P.th + P.d * len(P.c)); return collections.Counter({c: (S.get(c, 0.0) + k * basem.get(c, 0.0)) / (P.n + P.th) for c in basem})
class CtxM:
    """CtxPY plus per-key discounted first-char sums."""
    def __init__(s, d, th): s.X = CtxPY(d, th); s.S = collections.defaultdict(collections.Counter)
    def p(s, k, w, base): return s.X.p(k, w, base)
    def mass(s, k, basem):
        P = s.X.m.get(k); return basem if P is None else py_mass(P, s.S[k], basem)
    def update(s, k, w):
        P = s.X.m.get(k); c0 = P.c[w] if P is not None else 0
        s.S[k][w[0]] += max(c0 + 1 - s.X.d, 0) - max(c0 - s.X.d, 0); s.X.update(k, w)
def wb(C, keys, y, V):
    pr = 1.0 / V
    for k in keys:
        t = C.get(k)
        if not t: break
        N = sum(t.values()); T = len(t); pr = (t[y] + T * pr) / (N + T)
    return pr

def code_tilt(pages, cl, tilt, share=0.01, dg=0.6, tg=20.0, dc=0.5, tc=2.0, log=None):
    S3 = SC.Mix(cl); S5 = Spell(5); G = PY(dg, tg); Sg = collections.Counter()
    POS, PAGE, SECT, PRV, SUF = (CtxM(dc, tc) for _ in range(5)); GX = SpellX(3); XW = SpellX(3); LPS = SpellX(3)
    names = ["SPELL3", "CACHE", "SPELL5", "POS", "PAGE", "SECT", "PREV", "XW", "LPS", "PGS"]; K = len(names); W = {}
    Oc = collections.defaultdict(collections.Counter); chars = set("abcdefghijklmnopqrstuvwxyz")
    Lc = collections.defaultdict(collections.Counter); Pc = collections.defaultdict(collections.Counter)
    bits = collections.Counter(); lay_st = collections.Counter(); prevL = 0
    for pid, sect, lines in pages:
        prev = "<page>"; PGS = SpellX(3, parent=GX)
        for li, (ws, ps, st) in enumerate(lines):
            lay0 = bits["layout"]
            kp = (min(prevL, 12), li == 0); cp = Pc[kp]; bits["layout"] -= LOG2((cp[ps] + 0.5) / (sum(cp.values()) + 1.0)); cp[ps] += 1
            kl = (min(prevL, 20), ps); cl_ = Lc[kl]; L = len(ws); bits["layout"] -= LOG2((cl_[L] + 0.05) / (sum(cl_.values()) + 0.05 * 40)); cl_[L] += 1; prevL = L
            lay_st[st] += bits["layout"] - lay0
            for i, w in enumerate(ws):
                chars.update(w)
                p3 = S3.p(w); cache = G.p(w, p3); base = cache
                pos = ("s" if i == 0 else "e" if i == L - 1 else "m", ps and i == 0)
                xw_pre = (["<b>"] + units(prev)[-1:]) if prev != "<page>" else ["<pg>"]; lp_pre = ["<w>", f"<{pos[0]}{int(pos[1])}>"]
                pr = {"SPELL3": p3, "CACHE": cache, "SPELL5": S5.p(w), "POS": POS.p(pos, w, base), "PAGE": PAGE.p(pid, w, base), "SECT": SECT.p(sect, w, base),
                      "PREV": 0.5 * PRV.p(prev, w, base) + 0.5 * SUF.p(prev[-2:], w, base), "XW": XW.p(w, xw_pre), "LPS": LPS.p(w, lp_pre), "PGS": PGS.p(w)}
                wt = W.get(pos)
                if wt is None: wt = np.ones(K) / K
                pv = np.array([pr[n] for n in names]); pm = float(wt @ pv); f = w[0]
                if tilt:
                    m3 = mix_first(S3, chars); mg = py_mass(G, Sg, m3)
                    M = {"SPELL3": m3, "CACHE": mg, "SPELL5": spell_first(S5), "POS": POS.mass(pos, mg), "PAGE": PAGE.mass(pid, mg), "SECT": SECT.mass(sect, mg),
                         "XW": spellx_first(XW, xw_pre, XW.A), "LPS": spellx_first(LPS, lp_pre, LPS.A), "PGS": spellx_first(PGS, [], GX.A | PGS.A)}
                    a, b = PRV.mass(prev, mg), SUF.mass(prev[-2:], mg); M["PREV"] = collections.Counter({c: 0.5 * a.get(c, 0) + 0.5 * b.get(c, 0) for c in set(a) | set(b)})
                    Mm = collections.Counter()
                    for e, we in zip(names, wt):
                        for c, v in M[e].items(): Mm[c] += we * v
                    other = max(0.0, 1.0 - sum(Mm.values()))
                    pw = ws[i - 1][-1:] if i else "|"; V = len(chars) + 1
                    def r(c): return wb(Oc, [("p", pos), ("c", pos, pw)], c, V) / wb(Oc, [("p", pos)], c, V)
                    Z = sum(v * r(c) for c, v in Mm.items()) + other
                    pfin = pm * (r(f) if f in Mm else 1.0) / Z
                    for k in [("p", pos), ("c", pos, pw)]: Oc[k][f] += 1
                else: pfin = pm
                b_ = -LOG2(max(pfin, 1e-300)); bits[st] += b_
                if log is not None and st == "T": log.append(dict(w=w, bits=b_, pos=pos[0], pfirst=bool(pos[1])))
                post = wt * pv; post = post / post.sum() if post.sum() > 0 else wt; W[pos] = (1 - share) * post + share / K
                c0 = G.c[w]; Sg[f] += max(c0 + 1 - G.d, 0) - max(c0 - G.d, 0)
                S3.update(w); S5.update(w); G.update(w); POS.update(pos, w); PAGE.update(pid, w); SECT.update(sect, w); PRV.update(prev, w); SUF.update(prev[-2:], w)
                GX.update(w); XW.update(w, xw_pre); LPS.update(w, lp_pre); PGS.update(w); prev = w
    return dict(bits=dict(bits), layout_by_status=dict(lay_st))

def heldout(tilt):
    from vms.streams import _sp
    split0 = json.load(open(D / "ocr/split/folio_split.json")); pg = IL.vms_pages()
    tr = [x for x in pg if _sp(x[0], split0) != "test"]; te = [(p, s, [(ws, ps, "T") for ws, ps, _ in ls]) for p, s, ls in pg if _sp(p, split0) == "test"]
    log = []; r = code_tilt(tr + te, SC.classes(SC.vms_train_words(), 6), tilt, log=log, **hp)
    cls = lambda x: "L" if x["pos"] != "s" else ("P" if x["pfirst"] else "C")
    out = {c: float(sum(x["bits"] for x in log if cls(x) == c)) for c in "LCP"}; out["n"] = {c: sum(cls(x) == c for x in log) for c in "LCP"}
    out["layout"] = r["layout_by_status"]["T"]; out["total"] = out["L"] + out["C"] + out["P"] + out["layout"]; return tilt, out
def whole(a):
    text, tilt = a; pages = IL.get(text); r = code_tilt(pages, SC.classes([w for p, s, ls in pages for ws, ps, _ in ls for w in ws], 6), tilt, **hp)
    nw = sum(len(ws) for p, s, ls in pages for ws, ps, _ in ls); return text, tilt, sum(v for k, v in r["bits"].items() if k != "layout") / nw
if __name__ == "__main__":
    with ProcessPoolExecutor(6) as ex:
        H = dict(ex.map(heldout, [False, True])); W = list(ex.map(whole, [(t, x) for t in ("VMS", "wrap:bible:Latin", "verse:Maerlant") for x in (False, True)]))
    b, v = H[False], H[True]; wg = {t: dict((x, y) for tt, x, y in W if tt == t) for t in ("VMS", "wrap:bible:Latin", "verse:Maerlant")}
    g = {t: x[False] - x[True] for t, x in wg.items()}
    summ = dict(L_gain=(b["L"] - v["L"]) / b["n"]["L"], C_gain=(b["C"] - v["C"]) / b["n"]["C"], P_gain=(b["P"] - v["P"]) / b["n"]["P"], total_saved=b["total"] - v["total"],
                carries=bool((b["L"] - v["L"]) / b["n"]["L"] >= 0.10), whole_gain=g, vms_specific=bool(g["VMS"] >= 2 * max(g["wrap:bible:Latin"], g["verse:Maerlant"], 1e-9)))
    print(json.dumps({str(k): x for k, x in H.items()}, indent=1)); print(json.dumps(summ, indent=1))
    json.dump(dict(heldout={str(k): x for k, x in H.items()}, summary=summ, whole=W), open(D / "out_tilt.json", "w"), indent=1)
