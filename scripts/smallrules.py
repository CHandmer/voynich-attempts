"""Registered 2026-12-06 (reports/smallrules.md): can ~10 scribe-sized rules reproduce the corrected neighbour profile on held leaves?
Rules and every number they use come from plain counts on the FIT half (leaf split), quantised to 4-bit grids. No row-targeting, no ML fit.
  python -I scripts/smallrules.py fit     -> print rules + bits, write reports/smallrules_rules.json (no scoring)
  python -I scripts/smallrules.py run     -> score VMS held, Tak held, 5 seeds x (full, no-repeat, no-junction) -> reports/smallrules_raw.json
  python -I scripts/smallrules.py grade   -> reports/smallrules.json + tables for the report
Serial, one process. Guard: a legacy import rewrites data/out_glyph_entropy.json; writes to it are redirected to /dev/null."""
import builtins, os, sys, re, json, math, random, zlib, pathlib, collections
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
_ENT = (R / "data/out_glyph_entropy.json").resolve(); _open = builtins.open
def _guarded_open(path, mode="r", *a, **k):
    if isinstance(path, (str, os.PathLike)) and any(c in mode for c in "wax") and pathlib.Path(path).name == _ENT.name \
            and pathlib.Path(path).resolve() == _ENT:
        print('[guard] redirected write to out_glyph_entropy.json', file=sys.stderr); path = os.devnull
    return _open(path, mode, *a, **k)
builtins.open = _guarded_open
import census as C
import yardstick2 as Y
from core_syllable import dec   # guard stays installed: census.vms_pages imports the legacy chain lazily
import numpy as np

N_PRE, N_CORE, N_SUF = 6, 40, 14          # listed items: 60
JUNC_TOP, JUNC_LIFT = 4, 1.4              # junction statements: 4 commonest final glyphs; favoured prefixes = lift >= 1.4
CORE_OPEN_SHARE = 0.20                    # a prefix's usual core-opening glyphs: share >= 20% after that prefix
SUF_SHARE = 0.15                          # a core-ending glyph's usual suffixes: listed suffixes with share >= 15%
END_MIN = 0.05                            # ... stated only for core-ending glyphs that end >= 5% of fit-half words
LOGIT = [-6 + 0.7 * k for k in range(16)] # 4-bit probability grid (logit-spaced): 0.0025 .. 0.989
SEEDS = (1, 2, 3, 4, 5)
POS = ["W3", "W4", "W6", "W8", "W5pp"]; NUL = ["W1", "W2", "W7", "W9", "W9b"]; INFO = ["W4", "W6", "W8"]

def leaf(folio):
    """Physical leaf: numeric part of the folio id (f67r1 -> 67). The Rosettes foldout (f85*, fRos, f86*) is one sheet -> 85."""
    m = re.search(r"\d+", folio); n = int(m.group()) if m else 86
    return 85 if n == 86 else n
def half_of(p): return zlib.crc32(str(leaf(p["meta"]["folio"])).encode()) % 2
def qprob(p):
    if p <= 0: return 0.0
    x = math.log(p / (1 - p)) if p < 1 else 99; k = min(range(16), key=lambda i: abs(LOGIT[i] - x)); return 1 / (1 + math.exp(-LOGIT[k]))
def qweights(cnt):
    """4-bit half-octave weights: level = 15 + round(2 log2(f/fmax)), clipped to 1..15; weight = 2^((level-15)/2)."""
    fmax = max(cnt.values()); out = {}
    for k, v in cnt.items(): lv = max(1, min(15, 15 + round(2 * math.log2(v / fmax)))); out[k] = 2 ** ((lv - 15) / 2)
    return out
def last_glyph(w): return C.glyphs(w)[-1]

def build(fit_lines):
    D = [[dec(w) for w in l] for l in fit_lines]
    Pc = collections.Counter(p for l in D for p, c, s in l); Cc = collections.Counter(c for l in D for p, c, s in l); Sc = collections.Counter(s for l in D for p, c, s in l)
    N = sum(Pc.values()); inv = dict(prefix=len(Pc), core=len(Cc), suffix=len(Sc))
    pre = dict(Pc.most_common(N_PRE)); core = dict(Cc.most_common(N_CORE)); suf = dict(Sc.most_common(N_SUF))
    rules = dict(prefix=qweights(pre), core=qweights(core), suffix=qweights(suf), inventory=inv, coverage=dict(
        prefix=sum(pre.values()) / N, core=sum(core.values()) / N, suffix=sum(suf.values()) / N))
    # junction: final glyph of previous word -> favoured listed prefixes
    J = collections.defaultdict(collections.Counter); fin = collections.Counter()
    for l, dl in zip(fit_lines, D):
        for a, (p, c, s) in zip(l, dl[1:]): J[last_glyph(a)][p] += 1
        for w in l: fin[last_glyph(w)] += 1
    marg = {p: Pc[p] / N for p in Pc}; junc = {}
    for g, _ in fin.most_common(JUNC_TOP):
        n = sum(J[g].values()); fav = [p for p in pre if J[g][p] / n / marg[p] >= JUNC_LIFT]
        if not fav: continue
        S = sum(J[g][p] for p in fav) / n; M = sum(marg[p] for p in fav); pg = qprob((S - M) / (1 - M))
        if pg > 0: junc[g] = dict(favour=fav, p=pg)
    rules["junction"] = junc
    # prefix -> usual core-opening glyphs
    PO = collections.defaultdict(collections.Counter)
    for dl in D:
        for p, c, s in dl: PO[p][C.glyphs(c)[0]] += 1
    open_ = {}
    for p in pre:
        n = sum(PO[p].values()); A = [g for g, v in PO[p].most_common() if v / n >= CORE_OPEN_SHARE]
        open_[p] = dict(opens=A, p=qprob(sum(PO[p][g] for g in A) / n))
    rules["core_open"] = open_
    # core-ending glyph -> usual listed suffixes
    CE = collections.defaultdict(collections.Counter)
    for dl in D:
        for p, c, s in dl: CE[C.glyphs(c)[-1]][s] += 1
    ends = [g for g, v in CE.items() if sum(v.values()) / N >= END_MIN]; sufr = {}
    for g in ends:
        n = sum(CE[g].values()); B = [s for s in suf if CE[g][s] / n >= SUF_SHARE]
        if B: sufr[g] = dict(suffixes=B, p=qprob(sum(CE[g][s] for s in B) / n))
    rules["suffix_after"] = sufr
    rules["core_open_glyph_inventory"] = len({C.glyphs(c)[0] for c in Cc}); rules["final_glyph_inventory"] = len(fin)
    rules["core_end_glyph_inventory"] = len({C.glyphs(c)[-1] for c in Cc})
    # repeats, net of chance (chance = same count after shuffling words across lines within each page, 5 shuffles)
    rules["repeat"] = repeat_rates(fit_pages_global)
    return rules

def rep_counts(lines):
    a1 = n1 = a2 = n2 = 0
    for l in lines:
        for j in range(1, len(l)):
            n1 += 1; a1 += l[j] == l[j - 1]
            if j >= 2: n2 += 1; a2 += (l[j] != l[j - 1]) and l[j] in l[:j - 1]
    return a1 / n1, a2 / n2
def repeat_rates(pages):
    r1, r2 = rep_counts([l for p in pages for l in p["lines"]]); rng = random.Random(0); c1 = c2 = 0
    for _ in range(5):
        L = []
        for p in pages:
            w = [x for l in p["lines"] for x in l]; rng.shuffle(w); it = iter(w); L += [[next(it) for _ in l] for l in p["lines"]]
        x1, x2 = rep_counts(L); c1 += x1 / 5; c2 += x2 / 5
    return dict(raw_prev=r1, raw_earlier=r2, chance_prev=c1, chance_earlier=c2,
                prev=qprob(max(0, (r1 - c1) / (1 - c1))), earlier=qprob(max(0, (r2 - c2) / (1 - c2))))

def bits(r):
    L = lambda n: math.log2(n); inv = r["inventory"]; b = {}
    b["lists"] = N_PRE * L(inv["prefix"]) + N_CORE * L(inv["core"]) + N_SUF * L(inv["suffix"])
    b["list weights (4 bits each)"] = 4 * (N_PRE + N_CORE + N_SUF)
    b["junction"] = sum(L(r["final_glyph_inventory"]) + len(v["favour"]) * L(N_PRE) + 4 for v in r["junction"].values())
    b["core_open"] = sum(len(v["opens"]) * L(r["core_open_glyph_inventory"]) + 4 for v in r["core_open"].values())
    b["suffix_after"] = sum(L(r["core_end_glyph_inventory"]) + len(v["suffixes"]) * L(N_SUF) + 4 for v in r["suffix_after"].values())
    b["repeat"] = 8
    b["total"] = sum(b.values())
    nprob = len(r["junction"]) + len(r["core_open"]) + len(r["suffix_after"]) + 2
    b["brief formula (60 items x log2 inventory + 4 bits per probability, list weights excluded)"] = b["lists"] + 4 * nprob
    b["items listed in all tables"] = N_PRE + N_CORE + N_SUF + sum(len(v["favour"]) for v in r["junction"].values()) \
        + sum(len(v["opens"]) for v in r["core_open"].values()) + sum(len(v["suffixes"]) for v in r["suffix_after"].values())
    b["probabilities"] = nprob
    return {k: round(v, 1) for k, v in b.items()}

class Scribe:
    def __init__(self, r, junction=True, repeat=True):
        self.r, self.junction, self.repeat = r, junction, repeat
        self.pre = list(r["prefix"]); self.pw = [r["prefix"][k] for k in self.pre]
        self.core = list(r["core"]); self.cw = [r["core"][k] for k in self.core]
        self.suf = list(r["suffix"]); self.sw = [r["suffix"][k] for k in self.suf]
    def pick(self, items, wts, rng, keep=None):
        if keep is not None:
            ii = [i for i, x in enumerate(items) if keep(x)]
            if ii: return items[rng.choices(ii, [wts[i] for i in ii])[0]]
        return rng.choices(items, wts)[0]
    def word(self, prev, rng):
        r = self.r
        j = r["junction"].get(last_glyph(prev)) if (self.junction and prev) else None                     # rule 3
        p = self.pick(self.pre, self.pw, rng, (lambda x: x in j["favour"]) if j and rng.random() < j["p"] else None)  # rule 2
        o = r["core_open"].get(p)                                                                            # rule 5
        if o and o["opens"]:
            inn = rng.random() < o["p"]; c = self.pick(self.core, self.cw, rng, lambda x: (C.glyphs(x)[0] in o["opens"]) == inn)
        else: c = self.pick(self.core, self.cw, rng)                                                         # rule 4
        sa = r["suffix_after"].get(C.glyphs(c)[-1])                                                          # rule 7
        if sa:
            inn = rng.random() < sa["p"]; s = self.pick(self.suf, self.sw, rng, lambda x: (x in sa["suffixes"]) == inn)
        else: s = self.pick(self.suf, self.sw, rng)                                                          # rule 6
        return p + c + s
    def line(self, n, rng):
        out = []; rp = self.r["repeat"]
        for j in range(n):
            if self.repeat and j >= 1 and rng.random() < rp["prev"]: w = out[-1]                              # rule 8
            elif self.repeat and j >= 2 and rng.random() < rp["earlier"]: w = rng.choice(out[:-1])            # rule 9
            else: w = self.word(out[-1] if out else None, rng)
            out.append(w)
        return out

def lenstats(pages):
    L = [len(C.glyphs(w)) for p in pages for l in p["lines"] for w in l]
    pl = [len(C.glyphs(dec(w)[0])) if dec(w)[0] else 0 for p in pages for l in p["lines"] for w in l]
    sl = [len(C.glyphs(dec(w)[2])) if dec(w)[2] else 0 for p in pages for l in p["lines"] for w in l]
    types = len({w for p in pages for l in p["lines"] for w in l})
    return dict(wlen_mean=round(float(np.mean(L)), 3), wlen_var=round(float(np.var(L)), 3), prelen_var=round(float(np.var(pl)), 3),
                suflen_var=round(float(np.var(sl)), 3), types=types, tokens=len(L))

C.set_text_class("VMS")
V = C.vms_pages("ZL"); FIT = [p for p in V if half_of(p) == 0]; HELD = [p for p in V if half_of(p) == 1]
fit_pages_global = FIT

def describe(r):
    out = []
    pre = ", ".join(f"{k or '(none)'}:{w:.2f}" for k, w in r["prefix"].items())
    out.append(f"1. Build each word as prefix + core + suffix; write as many words as the line holds.")
    out.append(f"2. Pick a prefix from these {N_PRE}, weighted: {pre}.")
    js = "; ".join(f"after -{g}, favour {'/'.join(x or '(none)' for x in v['favour'])} (p={v['p']:.3f})" for g, v in r["junction"].items())
    out.append(f"3. Junction: look at how the previous word ended; with probability p take the prefix from the favoured set instead: {js}.")
    out.append(f"4. Pick a core from these {N_CORE}, weighted: " + ", ".join(f"{k}:{w:.2f}" for k, w in r["core"].items()) + ".")
    os_ = "; ".join(f"{k or '(none)'}- -> {'/'.join(v['opens'])} (p={v['p']:.3f})" for k, v in r["core_open"].items())
    out.append(f"5. After the prefix, the core usually opens with that prefix's glyphs (with probability p, else with some other glyph): {os_}.")
    out.append(f"6. Pick a suffix from these {N_SUF}, weighted: " + ", ".join(f"{k or '(none)'}:{w:.2f}" for k, w in r["suffix"].items()) + ".")
    ss = "; ".join(f"core ends -{g} -> {'/'.join(x or '(none)' for x in v['suffixes'])} (p={v['p']:.3f})" for g, v in r["suffix_after"].items())
    out.append(f"7. The suffix usually suits the core's last glyph (with probability p, else another listed suffix): {ss}.")
    rp = r["repeat"]
    out.append(f"8. Sometimes write the previous word again (p={rp['prev']:.4f}).")
    out.append(f"9. Otherwise, sometimes repeat an earlier word of the same line, not the previous one (p={rp['earlier']:.4f}).")
    return out

def score(name, cls_, pages):
    C.set_text_class(cls_); return Y.score((name, cls_, pages, True))[1]

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        r = build([l for p in FIT for l in p["lines"]]); b = bits(r)
        split = dict(fit_words=C.ntok(FIT), held_words=C.ntok(HELD), fit_leaves=len({leaf(p["meta"]["folio"]) for p in FIT}),
                     held_leaves=len({leaf(p["meta"]["folio"]) for p in HELD}), fit_pages=len(FIT), held_pages=len(HELD))
        json.dump(dict(rules=r, bits=b, split=split, text=describe(r)), open(R / "reports/smallrules_rules.json", "w"), indent=1)
        print(json.dumps(split)); print("\n".join(describe(r))); print(json.dumps(b, indent=1)); print("coverage", r["coverage"], "repeat", r["repeat"])
        rng = random.Random(0); sc = Scribe(r); print([" ".join(sc.line(8, rng)) for _ in range(3)])
    elif cmd == "run":
        rj = json.load(open(R / "reports/smallrules_rules.json")); r = rj["rules"]
        T = C.vms_pages("T"); TH = [p for p in T if half_of(p) == 1]
        res = dict(scored={}, lenstats={}, samples={})
        res["scored"]["VMS held"] = score("VMS held", "VMS", HELD); res["scored"]["Tak held"] = score("Tak held", "Takahashi", TH)
        C.set_text_class("VMS"); res["lenstats"]["VMS held"] = lenstats(HELD)
        for v, kw in (("Small", {}), ("Small-norepeat", dict(repeat=False)), ("Small-nojunction", dict(junction=False))):
            sc = Scribe(r, **kw)
            for s in SEEDS:
                rng = random.Random(s); C.set_text_class("VMS")
                P = [C.cp(p, [sc.line(len(l), rng) for l in p["lines"]]) for p in HELD]
                res["lenstats"][f"{v}:{s}"] = lenstats(P)
                if v == "Small" and s == 1: res["samples"]["gen"] = [" ".join(l) for l in P[3]["lines"][:5]]; res["samples"]["gen_folio"] = P[3]["meta"]["folio"]
                res["scored"][f"{v}:{s}"] = score(f"{v}:{s}", "VMS", P)
                json.dump(res, open(R / "reports/smallrules_raw.json", "w"), indent=1)
        res["samples"]["real"] = [" ".join(l) for l in HELD[3]["lines"][:5]]; res["samples"]["real_folio"] = HELD[3]["meta"]["folio"]
        json.dump(res, open(R / "reports/smallrules_raw.json", "w"), indent=1); print("done")
    elif cmd == "grade":
        D = json.load(open(R / "reports/smallrules_raw.json")); S = D["scored"]; Vh, Th = S["VMS held"], S["Tak held"]
        s = {k: max(Vh[k][1], abs(Vh[k][0] - Th[k][0])) for k in POS + NUL}
        def grade(x, rows):
            m = {k: abs(x[k][0] - Vh[k][0]) <= 2 * s[k] for k in rows}; over = [k for k in NUL if x[k][0] > Vh[k][0] + 2 * s[k]]
            v = "MATCH" if all(m.values()) and not over else "PARTIAL" if sum(m.values()) >= len(m) / 2 else "MISS"
            return dict(verdict=v, missed=[k for k in m if not m[k]], overshoot=over)
        out = dict(floor=s, vms_held={k: Vh[k][0] for k in POS + NUL}, tak_held={k: Th[k][0] for k in POS + NUL}, texts={}, counts={})
        for k, x in S.items():
            if k in ("VMS held", "Tak held"): continue
            out["texts"][k] = dict(registered=grade(x, POS), informative=grade(x, INFO), vals={r_: x[r_][0] for r_ in POS + NUL}, lenstats=D["lenstats"][k])
        for v in ("Small", "Small-norepeat", "Small-nojunction"):
            ks = [f"{v}:{x}" for x in SEEDS]; c = collections.Counter(out["texts"][k]["registered"]["verdict"] for k in ks)
            ci = collections.Counter(out["texts"][k]["informative"]["verdict"] for k in ks)
            hits = {r_: sum(abs(out["texts"][k]["vals"][r_] - Vh[r_][0]) <= 2 * s[r_] for k in ks) for r_ in POS}
            over = {r_: sum(out["texts"][k]["vals"][r_] > Vh[r_][0] + 2 * s[r_] for k in ks) for r_ in NUL}
            out["counts"][v] = dict(registered=dict(c), informative=dict(ci), row_hits=hits, null_overshoots=over)
        c = out["counts"]["Small"]["registered"]
        out["verdict"] = "MATCH" if c.get("MATCH", 0) >= 3 else "PARTIAL" if c.get("MATCH", 0) + c.get("PARTIAL", 0) >= 3 else "MISS"
        out["lenstats_vms_held"] = D["lenstats"]["VMS held"]; out["samples"] = D["samples"]
        json.dump(out, open(R / "reports/smallrules.json", "w"), indent=1)
        print("VERDICT", out["verdict"], json.dumps(out["counts"], indent=1))
        print("%-20s" % "row", *["%8s" % k for k in POS + NUL]); print("%-20s" % "VMS held", *["%8.4f" % Vh[k][0] for k in POS + NUL])
        print("%-20s" % "Tak held", *["%8.4f" % Th[k][0] for k in POS + NUL]); print("%-20s" % "floor s", *["%8.4f" % s[k] for k in POS + NUL])
        for k, x in out["texts"].items(): print("%-20s" % k, *["%8.4f" % x["vals"][r_] for r_ in POS + NUL], x["registered"]["verdict"], x["registered"]["missed"], x["registered"]["overshoot"], x["lenstats"]["wlen_mean"], x["lenstats"]["wlen_var"])
        print("VMS held lenstats", D["lenstats"]["VMS held"])
