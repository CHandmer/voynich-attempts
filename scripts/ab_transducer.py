"""Registered 2026-12-04 (NOTES): Currier A vs B as two keys, slot transducer. -> reports/ab_transducer.json
usage: ab_transducer.py [zl|own] [swap]"""
import sys, json, math, random, pathlib, itertools
from collections import Counter
from multiprocessing import Pool
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
from zodiac_variants import units
from word_structure_cls import dec
SRC = sys.argv[1] if len(sys.argv) > 1 else "zl"; SWAP = "swap" in sys.argv
K_ADD = 0.1
# ------------------------------------------------------------------ slot classes
class VSlots:
    PRE = ["-", "qo", "q", "o", "ch", "sh", "d", "y", "s", "l"]
    SUF = ["-", "aiiin", "aiin", "ain", "eedy", "edy", "dy", "eey", "ey", "y", "ol", "al", "or", "ar", "am", "an", "in", "s", "r", "l", "m", "o"]
    def __init__(self, core): self.CORE = sorted(core)
    @staticmethod
    def split(w): p, c, s = dec(units(w)); return p, tuple(c), s
    @staticmethod
    def join(p, c, s): return (units(p) if p != "-" else ()) + tuple(c) + (units(s) if s != "-" else ())
class LSlots:
    def __init__(self, letters): self.PRE = ["-"] + sorted(letters); self.SUF = list(self.PRE); self.CORE = sorted(letters)
    @staticmethod
    def split(w):
        if len(w) >= 3: return w[0], tuple(w[1:-1]), w[-1]
        if len(w) == 2: return w[0], (), w[1]
        return "-", tuple(w), "-"
    @staticmethod
    def join(p, c, s): return ((p,) if p != "-" else ()) + tuple(c) + ((s,) if s != "-" else ())
# ------------------------------------------------------------------ model
def build(types):   # types: Counter of unit tuples
    N = sum(types.values()); c3, c2 = Counter(), Counter()
    for t, n in types.items():
        s = ("<", "<") + t + (">",)
        for i in range(2, len(s)): c3[s[i - 2:i + 1]] += n; c2[s[i - 2:i]] += n
    return types, N, c3, c2
def score(model, target, V):
    types, N, c3, c2 = model; tot = 0.0; ntok = 0
    for t, n in target.items():
        s = ("<", "<") + t + (">",); lp = 0.0
        for i in range(2, len(s)): lp += math.log((c3[s[i - 2:i + 1]] + K_ADD) / (c2[s[i - 2:i]] + K_ADD * V))
        p = 0.5 * types.get(t, 0) / N + 0.5 * math.exp(lp); tot += -math.log2(p) * n; ntok += n
    return tot / ntok
def mapped(srcsplit, S, tab):
    P, Sf, C = tab; out = Counter()
    for (p, c, s), n in srcsplit.items(): out[S.join(P[p], tuple(C.get(u, u) for u in c), Sf[s])] += n
    return out
def fit(src_words, tgt_train, S, V, seed):
    srcsplit = Counter(S.split(w) for w in src_words); tgt = Counter(tgt_train)
    rng = random.Random(seed); best = None
    for r in range(4):
        if r == 0: tab = ({p: p for p in S.PRE}, {s: s for s in S.SUF}, {u: u for u in S.CORE})
        else:
            tab = tuple(dict(zip(L, rng.sample(L, len(L)))) for L in (S.PRE, S.SUF, S.CORE))
        cur = score(build(mapped(srcsplit, S, tab)), tgt, V)
        for sweep in range(3):
            entries = [(k, key) for k, L in enumerate((S.PRE, S.SUF, S.CORE)) for key in L]; rng.shuffle(entries)
            for k, key in entries:
                L = (S.PRE, S.SUF, S.CORE)[k]; old = tab[k][key]; bv, bs = old, cur
                for v in L:
                    if v == old: continue
                    tab[k][key] = v; sc = score(build(mapped(srcsplit, S, tab)), tgt, V)
                    if sc < bs: bv, bs = v, sc
                tab[k][key] = bv; cur = bs
        if best is None or cur < best[0]: best = (cur, [dict(t) for t in tab])
    return best[1], best[0], srcsplit
def evaluate(name, src_words, tgt_train, tgt_held, S, seed):
    V = len(S.CORE) + 2
    tab, obj, srcsplit = fit(src_words, [S.join(*S.split(w)) for w in tgt_train], S, V, seed)
    th = Counter(S.join(*S.split(w)) for w in tgt_held)
    Hid = score(build(Counter(S.join(*S.split(w)) for w in src_words)), th, V)
    Hmap = score(build(mapped(srcsplit, S, tab)), th, V)
    Hself = score(build(Counter(S.join(*S.split(w)) for w in tgt_train)), th, V)
    gap = Hid - Hself; d = Hid - Hmap
    r = dict(name=name, H_id=Hid, H_map=Hmap, H_self=Hself, gap=gap, delta=d, F=d / gap if abs(gap) > 1e-9 else None, train_obj=obj,
             changed=[[k, a, b] for k, t in zip("PSC", tab) for a, b in t.items() if a != b])
    print(f"{name:22s} Hid {Hid:6.3f} Hmap {Hmap:6.3f} Hself {Hself:6.3f} gap {gap:+.3f} delta {d:+.3f} F {r['F'] if r['F'] is None else round(r['F'], 3)} changed {len(r['changed'])}", flush=True)
    return r
# ------------------------------------------------------------------ data
def vms_pages():
    if SRC == "zl":
        import word_order_test as W
        pg = {}
        for l in W.parse(R / "data/raw/ZL3b-n.txt"):
            if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
            if l.props.get("I") != "H" or l.props.get("L") not in ("A", "B"): continue
            pg.setdefault((l.props["L"], l.page), []).extend(l.words)
        return pg
    from genre_wordorder import OWN
    P = json.load(open(R / "site/data/pages.json")); pg = {}
    for p in P:
        k = f"{p['i']:03d}"
        if p.get("section") == "herbal" and p.get("lang") in ("A", "B") and k in OWN: pg[(p["lang"], p["folios"][0])] = [w for l in OWN[k] for w in l]
    return pg
def folio(f): return "".join(ch for ch in f if ch.isdigit())
def by_folio(keys):
    fs = sorted({folio(f) for _, f in keys}, key=int); return fs
def take(pg, lang, fset): return [w for (L, f), ws in sorted(pg.items()) if L == lang and folio(f) in fset for w in ws]
JOBS = []
def main():
    pg = vms_pages(); rng = random.Random(42)
    fB = by_folio([k for k in pg if k[0] == "B"]); fBt, fBh = set(fB[0::2]), set(fB[1::2])
    if SWAP: fBt, fBh = fBh, fBt
    Btr, Bhe = take(pg, "B", fBt), take(pg, "B", fBh)
    fA = by_folio([k for k in pg if k[0] == "A"]); rng.shuffle(fA)
    Atr, used = [], set()
    for f in fA:
        if len(Atr) >= len(Btr): break
        Atr += take(pg, "A", {f}); used.add(f)
    rest = [f for f in sorted(set(fA) - used, key=int)]
    Ah1, Ah2 = take(pg, "A", set(rest[0::2])), take(pg, "A", set(rest[1::2]))
    print(f"[{SRC}{' swap' if SWAP else ''}] A-train {len(Atr)}  B-train {len(Btr)}  B-held {len(Bhe)}  A-held halves {len(Ah1)}/{len(Ah2)}", flush=True)
    core = {u for ws in (Atr, Btr, Bhe, Ah1, Ah2) for w in ws for u in VSlots.split(w)[1]} | set(units("".join(VSlots.PRE[1:]) + "".join(VSlots.SUF[1:])))
    S = VSlots(core); jobs = []
    jobs.append(("VMS A->B", Atr, Btr, Bhe, S, 1))
    jobs.append(("VMS B->A", Btr, Ah1[:len(Btr)] if len(Ah1) > len(Btr) else Ah1, Ah2, S, 2))
    Btypes = sorted(set(Btr) | set(Bhe))
    for k in range(3):   # C1 type-shuffled B
        r2 = random.Random(100 + k); perm = dict(zip(Btypes, r2.sample(Btypes, len(Btypes))))
        jobs.append((f"C1 typeshuf B s{k}", Atr, [perm[w] for w in Btr], [perm[w] for w in Bhe], S, 10 + k))
    allA = sorted(set(fA) - set()) 
    for k in range(3):   # C2 same key: fresh A-train subsample, target = other A folios split
        r2 = random.Random(200 + k); ff = list(fA); r2.shuffle(ff); tr, u = [], set()
        for f in ff:
            if len(tr) >= len(Btr): break
            tr += take(pg, "A", {f}); u.add(f)
        rr = [f for f in sorted(set(fA) - u, key=int)]
        jobs.append((f"C2 sameA s{k}", tr, take(pg, "A", set(rr[0::2])), take(pg, "A", set(rr[1::2])), S, 20 + k))
    for k in range(3):   # P1 planted VMS two-key
        r2 = random.Random(300 + k); tab = tuple(dict(zip(L, r2.sample(L, len(L)))) for L in (S.PRE, S.SUF, S.CORE))
        def rs(ws): return ["".join(S.join(tab[0][p], tuple(tab[2].get(u, u) for u in c), tab[1][s])) for p, c, s in map(S.split, ws)]
        jobs.append((f"P1 plantVMS k{k}", Atr, rs(Ah1), rs(Ah2), S, 30 + k))
    import multilang_stats as M
    C = M.corpora(0); lat = [w for w in C["Latin (Descartes+Pliny)"] if w.isalpha()]; ita = [w for w in C["Italian (Dante)"] if w.isalpha()]
    nA, nB, nH = len(Atr), len(Btr), len(Bhe)
    LA = lat[:nA]; LB = lat[len(lat) // 2: len(lat) // 2 + nB + nH]
    letters = sorted({ch for w in LA + LB + ita[:nB + nH] for ch in w}); LS = LSlots(letters)
    for k in range(2):
        r2 = random.Random(400 + k); pm = dict(zip(letters, r2.sample(letters, len(letters))))
        enc = ["".join(pm[ch] for ch in w) for w in LB]
        jobs.append((f"P2 Latin2key k{k}", LA, enc[:nB], enc[nB:], LS, 40 + k))
    IB = ita[:nB + nH]
    jobs.append(("P3 Latin->Italian", LA, IB[:nB], IB[nB:], LS, 50))
    with Pool(2) as pool: res = pool.starmap(evaluate, jobs)
    out = dict(src=SRC, swap=SWAP, sizes=dict(Atr=nA, Btr=nB, Bhe=nH), results=res)
    g = {r["name"]: r for r in res}
    F = lambda pre: [g[k]["F"] for k in g if k.startswith(pre)]
    D = lambda pre: [g[k]["delta"] for k in g if k.startswith(pre)]
    gapsC2 = [g[k]["gap"] for k in g if k.startswith("C2")]
    import statistics as st
    sdC2 = st.pstdev(gapsC2) if len(gapsC2) > 1 else 0
    v = g["VMS A->B"]
    V1 = v["gap"] >= 0.3 and v["gap"] >= 3 * sdC2
    V2 = st.mean(F("P1")) >= 0.6 and st.mean(F("P2")) >= 0.6
    out["validity"] = dict(V1=V1, V2=V2, vms_gap=v["gap"], sdC2_gap=sdC2, P1_meanF=st.mean(F("P1")), P2_meanF=st.mean(F("P2")))
    if not (V1 and V2): verdict = "VOID"
    else:
        c1 = max(F("C1")); fv = v["F"]
        if fv >= max(0.5 * st.mean(F("P1")), c1 + 0.15) and v["delta"] > max(D("C2")):
            verdict = "Compact re-spelling found (" + ("key-like" if fv > g["P3 Latin->Italian"]["F"] else "key vs dialect not separated") + "); needs replication"
        elif fv <= c1 + 0.05: verdict = "No re-spelling in this class beyond shape matching"
        else: verdict = "Undecided"
    out["verdict"] = verdict; print("VALIDITY", out["validity"]); print("VERDICT", verdict, flush=True)
    tag = SRC + ("_swap" if SWAP else "")
    json.dump(out, open(R / f"reports/ab_transducer{'' if tag == 'zl' else '_' + tag}.json", "w"), indent=1, default=str)
if __name__ == "__main__": main()
