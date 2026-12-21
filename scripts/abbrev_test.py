"""Registered 2026-12-06 (reports/abbrev.md): Latin under medieval scribal abbreviation vs the VMS on the yardstick2 interior rows.
-> reports/abbrev.json (graded), reports/abbrev_raw.json (all rows), reports/abbrev_examples.json (example lines only).
Usage: .venv/bin/python -I scripts/abbrev_test.py --examples   (no statistics)
       .venv/bin/python -I scripts/abbrev_test.py             (full run, one process)"""
import os, sys, re, json, math, random, pickle, pathlib, collections, unicodedata
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import numpy as np

# ---------------------------------------------------------------- sources (Latin prose, public domain)
def norm(text):
    t = unicodedata.normalize("NFKD", text.lower()); t = "".join(c for c in t if not unicodedata.combining(c))
    out = []
    for w in re.findall(r"[^\W\d_]+", t):
        if not re.fullmatch(r"[a-z]+", w): continue            # drops Greek-script words and any non-Latin-alphabet token
        out.append(w.replace("j", "i").replace("v", "u"))     # medieval i/j, u/v; roman numerals kept as words
    return out
def sources():
    D = R / "data/corpora"
    herb = open(D / "medieval/lat_med_herbal.txt", encoding="utf-8").read().split("\n")[2817:]   # prose part: Hildegard Physica + Isidore XVII
    return {"celsus5": norm(open(D / "genre/lat_celsus5.txt", encoding="utf-8").read()),
            "apicius": norm(open(D / "genre/lat_apicius.txt", encoding="utf-8").read()),
            "herbprose": norm("\n".join(herb))}

# ---------------------------------------------------------------- abbreviation signs (each sign = ONE private-use codepoint)
_SIGN = {}
def S(name):
    if name not in _SIGN: _SIGN[name] = chr(0xE000 + len(_SIGN))
    return _SIGN[name]
def show(w): return "".join(f"<{next(k for k, v in _SIGN.items() if v == c)}>" if 0xE000 <= ord(c) < 0xF900 else c for c in w)
VOW = set("aeiouy")
# light: Cappelli-style sigla for common words, prefix signs, ending signs
WORD_SIGLA = ["et", "est", "per", "pro", "prae", "pre", "quod", "quia", "qui", "quae", "autem", "enim", "non", "sunt", "esse",
              "cum", "uel", "sed", "ergo", "sicut", "item", "etiam", "tamen", "nunc", "tunc", "uero", "omnis", "omnia", "aliter"]
PREFIX = [("con", "con"), ("com", "con"), ("prae", "prae"), ("pre", "prae"), ("per", "per"), ("pro", "pro")]
LIGHT_END = ["que", "tur", "bus", "rum", "us"]          # plus vowel+final m -> macron vowel (one codepoint, e.g. u-macron for -um)
def light_word(w):
    if w in WORD_SIGLA: return S("w:" + w)
    pre, rest = "", w
    for p, sg in PREFIX:
        if w.startswith(p) and len(w) >= len(p) + 2: pre, rest = S("p:" + sg), w[len(p):]; break
    for e in LIGHT_END:
        if rest.endswith(e) and len(rest) > len(e): return pre + rest[:-len(e)] + S("e:" + e)
    if len(rest) >= 3 and rest[-1] == "m" and rest[-2] in VOW: return pre + rest[:-2] + S("m:" + rest[-2])
    return pre + rest
# full ending inventory (heavy suspension and extreme), longest match first; and the ending CLASSES
END_CLASS = {"K1_sm": "us um is es as os am em im ius ium ias ios ies ns x", "K2_rum": "orum arum rum", "K3_bus": "ibus abus ebus bus",
             "K4_vow": "ae a e i o u", "K5_verb": "at et it unt ant ent int nt", "K6_r": "ntur tur ur er or", "K7_que": "que"}
CLS = {e: k for k, v in END_CLASS.items() for e in v.split()}
ENDS = sorted(CLS, key=len, reverse=True)
def ending(w, minstem):
    for e in ENDS:
        if w.endswith(e) and len(w) - len(e) >= minstem: return e
    return ""
def esign(e, cls):
    if not e: return S("e:none")
    return S("c:" + CLS[e]) if cls else S("e:" + e)
# heavy: contraction of nomina sacra and common herbal/medical stems (stem skeleton + ending sign), suspension of long words
CONTRACT = ("deus domin sanct spirit christ iesu omn grati nihil nichil mater pater frater aqu herb radic radix foli semin semen ole uin acet "
            "pulu misericord hom corpor corpus medic morb dolor calid frigid sicc humid uirtut uirtus natur quoniam secund quantum tantum "
            "aliqu alius alia aliud nobis uobis eius ipse ipsa ipsum ill ist hoc haec").split()
CONTRACT.sort(key=len, reverse=True)
def skel(stem): return (stem[0] + "".join(c for c in stem[1:] if c not in VOW))[:3] or stem[:1]
def heavy_word(w, cls):
    for st in CONTRACT:
        if w.startswith(st):
            e = ending(w, 1); stem = w[:len(w) - len(e)] if e else w
            return skel(stem) + S("x:contr") + (esign(e, cls) if e else "")
    if w in WORD_SIGLA: return S("w:" + w)
    if len(w) >= 6:
        pre, rest = "", w
        for p, sg in PREFIX:
            if w.startswith(p) and len(w) >= len(p) + 2: pre, rest = S("p:" + sg), w[len(p):]; break
        e = ending(rest, 3)
        return pre + rest[:3] + esign(e, cls)
    return light_word(w)
def extreme_word(w, cls):
    i = 0
    if w.startswith("qu"): i = 2
    while i < len(w) and w[i] not in VOW: i += 1
    if i == 0:                                   # vowel-initial: the vowel plus the following consonant cluster
        i = 1
        while i < len(w) and w[i] not in VOW: i += 1
    stem = w[:min(i, 3)]
    e = ending(w, len(stem))
    return stem + esign(e, cls)
SCHEMES = {"plain": lambda w: w, "light": light_word, "heavy": lambda w: heavy_word(w, False), "heavy-class": lambda w: heavy_word(w, True),
           "extreme": lambda w: extreme_word(w, False), "extreme-class": lambda w: extreme_word(w, True)}

# ---------------------------------------------------------------- texts (wrap once on plaintext, abbreviate words in place)
def mapped(P, f): return [dict(p, lines=[[f(w) for w in l] for l in p["lines"]]) for p in P]
def plaintext_pages(words, seed=7):
    import cc, w9_cipher_plants as WP
    return WP.pages(cc.layout(words, seed))     # VMS-shaped lines and pages (own-OCR line/page length draws), as in w9_cipher_plants
def shuffle_interior(P, seed=7):
    rng = random.Random(seed)
    return [dict(p, lines=[(l[:1] + rng.sample(l[1:-1], len(l) - 2) + l[-1:]) if len(l) >= 4 else list(l) for l in p["lines"]]) for p in P]

# ---------------------------------------------------------------- descriptive statistics
def toks(P): return [w for p in P for l in p["lines"] for w in l]
def cov_glyph(P):
    """share of adjacent pairs (within lines) with prev word in the text's top-30 types AND rest-of-word (glyph units) in the top-60 rests:
    the two buckets W9 conditions on (census.w9_pairs)."""
    import census as C
    W = collections.Counter(toks(P)); topw = {w for w, _ in W.most_common(30)}
    RR = collections.Counter("".join(C.glyphs(w)[1:]) for w in toks(P)); topr = {r for r, _ in RR.most_common(60)}
    pr = [(a, b) for p in P for l in p["lines"] for a, b in zip(l, l[1:])]
    return float(np.mean([a in topw and "".join(C.glyphs(b)[1:]) in topr for a, b in pr]))
def H(c): n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values())
def h2_units(ws, units):
    s = []
    for w in ws: s += list(units(w)) + [" "]
    c1 = collections.Counter(s); c2 = collections.Counter(zip(s, s[1:])); return H(c2) - H(c1)
def describe(P, NT=10000):
    import census as C
    T = toks(P); t = T[:NT]; L = np.array([len(C.glyphs(w)) for w in T])
    hist = collections.Counter(min(int(x), 12) for x in L)
    return dict(ntok=len(T), types=len(set(T)), ttr_at_10k=len(set(t)) / len(t) if len(t) >= NT else None, ttr_n=len(t),
                wlen_mean=float(L.mean()), wlen_sd=float(L.std()), wlen_hist={k: hist[k] / len(L) for k in range(1, 13)},
                h2_glyph_10k=h2_units(t, C.glyphs), h2_char_10k=h2_units(t, lambda w: tuple(w)),
                coverage_full=cov_glyph(P))

# ---------------------------------------------------------------- yardstick2 rows (reuse its code)
ROWIDS = ["W1", "W2", "W3", "W4", "W9", "W9b"]
def rows(name, cls_, P):
    import census as C, yardstick2 as Y
    C.set_text_class(cls_); Pi = Y.interior(P); out = {}
    eva = cls_ in ("VMS", "Takahashi")
    for rid in ROWIDS + (["W6", "W7", "W8"] if eva else []): out[rid] = Y.summ(Y.ROW[rid]["f"], "line", Pi)
    out["W5pp"] = Y.summ(Y.ROW["W5"]["f"], "pp", Pi)
    out["coverage_interior"] = cov_glyph(Pi); out.update(describe(P))
    print(name, {k: (v[0] if isinstance(v, list) else round(v, 4) if isinstance(v, float) else None) for k, v in out.items() if k in ROWIDS + ["W5pp", "coverage_interior", "ttr_at_10k", "wlen_mean", "h2_glyph_10k"]}, flush=True)
    return out

def examples():
    src = sources(); out = {}
    _ = [f(w) for f in SCHEMES.values() for w in src["celsus5"]]       # register every sign in a fixed order
    for k, ws in src.items():
        P = plaintext_pages(ws); lines = [l for p in P for l in p["lines"] if len(l) >= 6][10:15]
        out[k] = {s: [" ".join(show(f(w)) for w in l) for l in lines] for s, f in SCHEMES.items()}
    import census as C
    V = C.vms_pages("ZL"); out["VMS_ZL"] = [" ".join(l) for l in [l for p in V for l in p["lines"] if len(l) >= 6][10:15]]
    out["signs"] = {k: f"U+{ord(v):04X}" for k, v in _SIGN.items()}
    out["n_tokens"] = {k: len(v) for k, v in src.items()}
    return out

if __name__ == "__main__" and "--grade" not in sys.argv and "--explore" not in sys.argv:
    if "--examples" in sys.argv:
        ex = examples(); json.dump(ex, open(R / "reports/abbrev_examples.json", "w"), indent=1, ensure_ascii=False)
        for k in ("celsus5", "apicius", "herbprose"):
            print("==", k, ex["n_tokens"][k])
            for s, ls in ex[k].items(): print(f"  [{s}]", ls[0][:200])
        print("== VMS", ex["VMS_ZL"][0]); print("signs", len(ex["signs"])); sys.exit()
    import census as C, yardstick2 as Y
    src = sources(); raw = {}
    V = C.vms_pages("ZL"); raw["VMS"] = rows("VMS", "VMS", V); raw["Takahashi"] = rows("Takahashi", "Takahashi", C.vms_pages("T"))
    rng = random.Random(7)   # negative control exactly as yardstick2.texts()
    neg = [C.cp(p, [(l[:1] + rng.sample(l[1:-1], len(l) - 2) + l[-1:]) if len(l) >= 4 else list(l) for l in p["lines"]]) for p in V]
    raw["VMS negctrl-line"] = rows("VMS negctrl-line", "VMS", neg)
    order = random.Random(11).sample(range(len(V)), len(V)); Vm, n = [], 0   # matched-size VMS (~15k tokens, seeded page order)
    for i in order:
        if n >= 15000: break
        Vm.append(V[i]); n += C.ntok([V[i]])
    raw["VMS matched15k"] = rows("VMS matched15k", "VMS", Vm)
    cache = pickle.load(open(C.CACHE, "rb")); BL = [dict(p, lines=[[norm(w)[0] if norm(w) else w for w in l] for l in p["lines"]]) for p in cache["Bible:Latin"]]
    texts = [("bible", BL)] + [(k, plaintext_pages(ws)) for k, ws in src.items()]
    for k, P in texts:
        for s, f in SCHEMES.items():
            Q = mapped(P, f); raw[f"{k}:{s}"] = rows(f"{k}:{s}", "abbr", Q)
            raw[f"{k}:{s}:shuf"] = rows(f"{k}:{s}:shuf", "abbr", shuffle_interior(Q))
        json.dump(raw, open(R / "reports/abbrev_raw.json", "w"), indent=1)
    raw["_signs"] = {k: f"U+{ord(v):04X}" for k, v in _SIGN.items()}
    json.dump(raw, open(R / "reports/abbrev_raw.json", "w"), indent=1); print("done", flush=True)

# ---------------------------------------------------------------- grading (registered rule; added after the run, rule unchanged)
def grade():
    D = json.load(open(R / "reports/abbrev_raw.json")); Y = json.load(open(R / "reports/yardstick2.json")); s = Y["floor"]; Y2 = json.load(open(R / "reports/yardstick2_raw.json"))
    V = D["VMS"]; covV = V["coverage_interior"]; SRC = ["celsus5", "apicius", "herbprose"]; AB = ["light", "heavy", "heavy-class", "extreme", "extreme-class"]
    gates = dict(repro_VMS_W9=abs(V["W9"][0] - Y2["VMS"]["W9"][0]) <= 1e-3, repro_VMS_W3=abs(V["W3"][0] - Y2["VMS"]["W3"][0]) <= 1e-3,
                 repro_Bible_W9=abs(D["bible:plain"]["W9"][0] - Y2["Bible:Latin"]["W9"][0]) <= 1e-3, neg_VMS_W9_z=D["VMS negctrl-line"]["W9"][2])
    gates["neg_ok"] = abs(gates["neg_VMS_W9_z"]) < 2
    pos = {}
    for k in SRC:
        for sc in ("plain", "light"):
            pos[f"{k}:{sc}"] = dict(z=D[f"{k}:{sc}"]["W9"][2], shuf_z=D[f"{k}:{sc}:shuf"]["W9"][2], ok=D[f"{k}:{sc}"]["W9"][2] > 3 and abs(D[f"{k}:{sc}:shuf"]["W9"][2]) < 2)
    gates["pos"] = pos; gates["pos_ok"] = all(v["ok"] for v in pos.values())
    cells = {}
    for k in SRC + ["bible"]:
        for sc in ["plain"] + AB:
            x = D[f"{k}:{sc}"]; w9 = abs(x["W9"][0] - V["W9"][0]) <= 2 * s["W9"]; cv = abs(x["coverage_interior"] - covV) <= 0.035
            w3 = abs(x["W3"][0] - V["W3"][0]) <= 2 * s["W3"]; w4 = abs(x["W4"][0] - V["W4"][0]) <= 2 * s["W4"]
            out = "REACHED" if (w9 and cv and w3 and w4) else "PARTIAL" if (w9 and cv) else "MISS"
            cells[f"{k}:{sc}"] = dict(outcome=out, W9in=w9, COVin=cv, W3in=w3, W4in=w4, W9=x["W9"], W3=x["W3"], W4=x["W4"], W5pp=x["W5pp"], W1=x["W1"], W2=x["W2"], W9b=x["W9b"],
                                      coverage_interior=x["coverage_interior"], coverage_full=x["coverage_full"], ttr_at_10k=x["ttr_at_10k"], types=x["types"], ntok=x["ntok"],
                                      wlen_mean=x["wlen_mean"], wlen_sd=x["wlen_sd"], h2_glyph_10k=x["h2_glyph_10k"], shuf_W9=D[f"{k}:{sc}:shuf"]["W9"], test=(k in SRC and sc in AB))
    test = {k: v for k, v in cells.items() if v["test"]}
    reached = collections.Counter(k.split(":")[1] for k, v in test.items() if v["outcome"] == "REACHED")
    if any(n >= 2 for n in reached.values()): verdict = "REACHED"
    elif not any(v["W9in"] and v["COVin"] for v in test.values()): verdict = "DISFAVOURED"
    else: verdict = "NOT SUPPORTED"
    ref = {n: {r: D[n][r] for r in ["W1", "W2", "W3", "W4", "W9", "W9b", "W5pp"]} | {k: D[n][k] for k in ("coverage_interior", "coverage_full", "ttr_at_10k", "types", "ntok", "wlen_mean", "wlen_sd", "h2_glyph_10k", "h2_char_10k", "wlen_hist")}
           for n in ("VMS", "Takahashi", "VMS matched15k", "VMS negctrl-line")}
    res = dict(gates=gates, floor={r: s[r] for r in ("W3", "W4", "W9", "W9b", "W5pp", "W1", "W2")}, coverage_band=[covV - 0.035, covV + 0.035], vms=ref, cells=cells, verdict=verdict,
               n_test_cells=len(test), n_W9in=sum(v["W9in"] for v in test.values()), n_COVin=sum(v["COVin"] for v in test.values()), n_both=sum(v["W9in"] and v["COVin"] for v in test.values()))
    json.dump(res, open(R / "reports/abbrev.json", "w"), indent=1)
    print("GATES", {k: v for k, v in gates.items() if k != "pos"}); [print(" pos", k, v) for k, v in pos.items()]
    print(f"VMS W9 {V['W9'][0]:.4f} cov {covV:.3f} W3 {V['W3'][0]:.3f} W4 {V['W4'][0]:.3f}")
    for k, v in cells.items():
        print(f"{k:26s} W9 {v['W9'][0]:+.4f} (z {v['W9'][2]:+5.1f}) shuf {v['shuf_W9'][0]:+.4f} (z {v['shuf_W9'][2]:+5.1f}) cov {v['coverage_interior']:.3f} W3 {v['W3'][0]:.3f} W4 {v['W4'][0]:+.3f} W5pp {v['W5pp'][0]:+.4f} ttr {v['ttr_at_10k']:.3f} wl {v['wlen_mean']:.2f} h2 {v['h2_glyph_10k']:.2f} {v['outcome']}{'' if v['test'] else ' (ref)'}")
    print("VERDICT", verdict, "W9in", res["n_W9in"], "COVin", res["n_COVin"], "both", res["n_both"], "of", len(test))
if __name__ == "__main__" and "--grade" in sys.argv: grade()

# ---------------------------------------------------------------- EXPLORATORY (post hoc, not registered): word-level order MI
# W9 conditions on the next word's first glyph, so a sign that turns a whole function word into one glyph moves its identity into
# the conditioned-out part. W9w = I(prev word top-30; next word top-60) on interior pairs, census line null: invariant to any
# one-to-one respelling, so it shows whether a W9 drop is lost word order or only relabelling.
def explore():
    import census as C, yardstick2 as Y
    def w9w(P):
        W = collections.Counter(w for p in P for l in p["lines"] for w in l); a = {w for w, _ in W.most_common(30)}; b = {w for w, _ in W.most_common(60)}
        return C.pmi_terms(P, lambda p: [(x if x in a else ".", y if y in b else ".") for l in p["lines"] for x, y in zip(l, l[1:])])
    out = {}; V = C.vms_pages("ZL")
    C.set_text_class("VMS"); out["VMS"] = Y.summ(w9w, "line", Y.interior(V)); C.set_text_class("Takahashi"); out["Takahashi"] = Y.summ(w9w, "line", Y.interior(C.vms_pages("T")))
    print("VMS", out["VMS"], "Tak", out["Takahashi"], flush=True)
    C.set_text_class("abbr")
    for k, ws in sources().items():
        P = plaintext_pages(ws)
        for s, f in SCHEMES.items():
            out[f"{k}:{s}"] = Y.summ(w9w, "line", Y.interior(mapped(P, f))); print(k, s, out[f"{k}:{s}"], flush=True)
    json.dump(out, open(R / "reports/abbrev_explore.json", "w"), indent=1)
if __name__ == "__main__" and "--explore" in sys.argv: explore()
