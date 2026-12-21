"""Pre-registered 2026-11-21 (NOTES): generator = coder. Online (from empty) mixture coders M_char < M_cache < M_var
(M_var adds page/global one-edit variant experts). Bits per character; Delta_V = M_cache - M_var; H2 = sample M_var and
score the battery against the own-OCR reference. -> data/out_procedure_coder.json"""
import sys, json, math, pathlib, random, subprocess, time
from collections import Counter, defaultdict
import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
from vms.battery import battery, NAMES
ORDER = 5; TERM = " "

class CharWB:
    """Witten-Bell interpolated char model; counts updated only by update(word)."""
    def __init__(self, alphabet):
        self.A = sorted(set(alphabet) | {TERM}); self.c = defaultdict(Counter); self.n = Counter(); self.hist = "\f"
    def dist(self, h):
        p = {a: 1 / len(self.A) for a in self.A}
        for k in range(0, ORDER + 1):
            if k > len(h): break
            ctx = h[len(h) - k:]; n = self.n[ctx]
            if not n: break
            cc = self.c[ctx]; T = len(cc)
            p = {a: (cc.get(a, 0) + T * p[a]) / (n + T) for a in self.A}
        return p
    def logp(self, w):
        h = self.hist; lp = 0.0
        for ch in w + TERM:
            lp += math.log2(self.dist(h)[ch]); h = (h + ch)[-ORDER:]
        return lp
    def sample(self, rng, cap=30):
        h = self.hist; w = ""
        for _ in range(cap):
            p = self.dist(h); a = rng.choices(self.A, weights=[p[x] for x in self.A])[0]
            if a == TERM: break
            w += a; h = (h + a)[-ORDER:]
        return w or self.A[1]
    def update(self, w):
        h = self.hist
        for ch in w + TERM:
            for k in range(0, ORDER + 1):
                if k > len(h): break
                ctx = h[len(h) - k:]; self.c[ctx][ch] += 1; self.n[ctx] += 1
            h = (h + ch)[-ORDER:]
        self.hist = h
    def mark(self, m): self.hist = (self.hist + m)[-ORDER:]

class Coder:
    EXP = ["char", "global", "page", "ctx", "pvar", "gvar"]
    def __init__(self, alphabet):
        self.cm = CharWB(alphabet); self.alph = sorted(set(alphabet)); self.N1 = {}
        self.G = Counter(); self.Gt = []; self.types = []; self.P = Counter(); self.Pt = []; self.ctx = defaultdict(list)
        self.alpha = {m: {e: 1.0 for e in ex} for m, ex in (("cache", self.EXP[:4]), ("var", self.EXP))}
        self.bits = {"char": [], "cache": [], "var": []}; self.chars = []
    def n1(self, u):
        if u not in self.N1:
            s = set()
            for j in range(len(u) + 1):
                for a in self.alph: s.add(u[:j] + a + u[j:])
            for j in range(len(u)):
                s.add(u[:j] + u[j + 1:])
                for a in self.alph: s.add(u[:j] + a + u[j + 1:])
            s.discard(u); s.discard(""); self.N1[u] = sorted(s)
        return self.N1[u]
    def new_page(self): self.P = Counter(); self.Pt = []; self.cm.mark("\f")
    def new_line(self): self.cm.mark("\n")
    def key(self, i, prev): return "^" if i == 0 else prev[-1]
    def experts(self, w, k):
        """probability of w under each active expert (empty-support experts absent)."""
        e = {"char": 2 ** self.cm.logp(w)}
        if self.Gt: e["global"] = self.G[w] / len(self.Gt)
        if self.Pt: e["page"] = self.P[w] / len(self.Pt)
        if self.ctx[k]: e["ctx"] = self.ctxc[k][w] / len(self.ctx[k])
        if self.Pt:
            e["pvar"] = sum(self.P[u] / len(self.Pt) / len(self.n1(u)) for u in self.P if len(u) - 1 <= len(w) <= len(u) + 1 and Levenshtein.distance(u, w, score_cutoff=1) == 1)
        if self.Gt:
            hits = process.extract(w, self.types, scorer=Levenshtein.distance, score_cutoff=1, limit=None)
            e["gvar"] = sum(self.G[u] / len(self.Gt) / len(self.n1(u)) for u, d, _ in hits if d == 1)
        return e
    def mix(self, m, e):
        a = self.alpha[m]; act = [x for x in a if x in e]; Z = sum(a[x] for x in act)
        pi = {x: a[x] / Z for x in act}; P = sum(pi[x] * e[x] for x in act); assert 0 < P <= 1 + 1e-9, (m, P)
        return P, pi
    def observe(self, w, k, code=True):
        if code:
            e = self.experts(w, k); self.bits["char"].append(-math.log2(e["char"]))
            for m in ("cache", "var"):
                P, pi = self.mix(m, e); self.bits[m].append(-math.log2(P))
                for x in pi: self.alpha[m][x] += pi[x] * e[x] / P
            self.chars.append(len(w) + 1)
        self.cm.update(w)
        if w not in self.G: self.types.append(w)
        self.G[w] += 1; self.Gt.append(w); self.P[w] += 1; self.Pt.append(w); self.ctx[k].append(w); self.ctxc[k][w] += 1
    ctxc = None
    def sample(self, k, rng):
        a = self.alpha["var"]; act = ["char"] + (["global", "gvar"] if self.Gt else []) + (["page", "pvar"] if self.Pt else []) + (["ctx"] if self.ctx[k] else [])
        x = rng.choices(act, weights=[a[y] for y in act])[0]
        if x == "char": return self.cm.sample(rng)
        if x == "global": return rng.choice(self.Gt)
        if x == "page": return rng.choice(self.Pt)
        if x == "ctx": return rng.choice(self.ctx[k])
        u = rng.choice(self.Pt if x == "pvar" else self.Gt); return rng.choice(self.n1(u))

def make(alphabet):
    c = Coder(alphabet); c.ctxc = defaultdict(Counter); return c

def run(pages, name):
    t0 = time.time(); alph = {ch for p in pages for l in p for w in l for ch in w}; c = make(alph)
    for p in pages:
        c.new_page()
        for li, l in enumerate(p):
            if li: c.new_line()
            for i, w in enumerate(l): c.observe(w, c.key(i, l[i - 1] if i else None))
    ch = np.array(c.chars, float); out = {"tokens": len(ch), "chars": int(ch.sum()), "alphabet": len(alph)}
    half = int(np.searchsorted(np.cumsum(ch), ch.sum() / 2))
    for m in c.bits:
        b = np.array(c.bits[m]); out[m] = float(b.sum() / ch.sum()); out[m + "_2nd"] = float(b[half:].sum() / ch[half:].sum()); out[m + "_per_word"] = float(b.mean())
    out["dC"] = out["char"] - out["cache"]; out["dV"] = out["cache"] - out["var"]; out["dV_2nd"] = out["cache_2nd"] - out["var_2nd"]
    out["weights_var"] = {k: v / sum(c.alpha["var"].values()) for k, v in c.alpha["var"].items()}
    txt = "\f".join("\n".join(" ".join(l) for l in p) for p in pages).encode()
    for nm, cmd in (("xz", ["xz", "-9e", "-c"]), ("bzip2", ["bzip2", "-9", "-c"])):
        out[nm] = len(subprocess.run(cmd, input=txt, capture_output=True).stdout) * 8 / ch.sum()
    print(f"{name:34s} tok {len(ch):6d} | char {out['char']:.3f} cache {out['cache']:.3f} var {out['var']:.3f} bits/char | dC {out['dC']:.3f} dV {out['dV']:.3f} (2nd half {out['dV_2nd']:.3f}) | var {out['var_per_word']:.2f} bits/word | xz {out['xz']:.3f} bzip2 {out['bzip2']:.3f} | {time.time() - t0:.0f}s", flush=True)
    return out

def checks():
    rng = random.Random(1); c = make("abcdefg")
    for _ in range(300): c.observe("".join(rng.choices("abcdefg", k=rng.randint(1, 6))), "^")
    for _ in range(50):
        h = "".join(rng.choices("abcdefg ", k=rng.randint(0, 6))); s = sum(c.cm.dist(h).values()); assert abs(s - 1) < 1e-9, s
    for u in ("a", "abc", "gfedc"): n = c.n1(u); assert len(n) == len(set(n)) and u not in n and all(Levenshtein.distance(u, x) == 1 for x in n)
    print("normalisation checks passed", flush=True)

def layout_pages(words, own):
    pg, it = [], iter(words)
    while True:
        for p in own:
            np_ = []
            for l in p:
                l2 = [w for _, w in zip(l, it)]
                if not l2: return pg + ([np_] if np_ else [])
                np_.append(l2)
            pg.append(np_)

if __name__ == "__main__":
    checks(); OUT = {}
    own = json.load(open(D / "ocr/own_transcription.json"))
    OWN = [[[w for w in t.split() if "?" not in w] for _, t in own[sc] if [w for w in t.split() if "?" not in w]] for sc in sorted(own)]
    OWN = [p for p in OWN if p]
    isB = lambda p: sum(w.endswith("edy") for l in p for w in l) / max(1, sum(len(l) for l in p)) >= 0.05
    OUT["VMS own"] = run(OWN, "VMS own OCR (primary)")
    OUT["VMS own A"] = run([p for p in OWN if not isB(p)], "VMS own, A-like pages")
    OUT["VMS own B"] = run([p for p in OWN if isB(p)], "VMS own, B-like pages")
    import genre_wordorder as GW
    OUT["ZL"] = run(list(GW.vms_zl().values()), "ZL (external check)")
    import multilang_stats as M
    C = M.corpora(10 ** 9)
    LK = ["Latin (Descartes+Pliny)", "Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Italian (Dante)", "German (Faust)", "Old Czech (ces_old)"]
    for k in LK:
        OUT[k] = run(layout_pages([x for x in C[k] if x][:35000], OWN), k[:34])
    json.dump(OUT, open(D / "out_procedure_coder.json", "w"), indent=1)
    import shootout as SH
    OUT["G2"] = run([v for s in range(3) for v in SH.GENS["G2 self-citation"](s).values()], "G2 self-citation (3 seeds)")
    import gen_crosspage as GX
    OUT["G2x"] = run(GX.G2x(0), "G2x cross-page copier")
    import g13_model as G13
    ch = json.load(open(D / "out_g13.json"))["chosen"]; a_, b_, l_, v_ = map(float, ch.split(","))
    OUT["G13"] = run([ls for f, spl, ls in G13.gen(0, a_, b_, l_, v_)], "G13 (ZL-fitted)")
    json.dump(OUT, open(D / "out_procedure_coder.json", "w"), indent=1)
    lang = [OUT[k]["dV"] for k in LK]; valid = OUT["G2"]["dV"] > max(lang); v = OUT["VMS own"]["dV"]
    H1 = "INVALID (G2 copying not detected above languages)" if not valid else ("distinctive" if v > 2 * max(lang) and v >= 0.03 else "not distinctive")
    OUT["H1"] = dict(valid=valid, dV_vms=v, dV_lang_max=max(lang), verdict=H1); print("H1:", H1, f"(VMS dV {v:.3f}, language max {max(lang):.3f}, G2 {OUT['G2']['dV']:.3f})", flush=True)
    # H2: regenerate from M_var, 10 seeds, own layout
    gw = json.load(open(D / "out_genre_wordorder.json")); ref, tol0 = gw["ref"], gw["tol"]; alph = {ch for p in OWN for l in p for w in l for ch in w}; runs = []
    for s in range(10):
        rng = random.Random(s); c = make(alph); gen = {}
        for pi, p in enumerate(OWN):
            c.new_page(); np_ = []
            for li, l in enumerate(p):
                if li: c.new_line()
                line = []
                for i in range(len(l)):
                    k = c.key(i, line[-1] if i else None); w = c.sample(k, rng); c.observe(w, k); line.append(w)  # coding the sample keeps the mixture weights evolving exactly as the coder's
                np_.append(line)
            gen[pi] = np_
        runs.append(battery(gen, seed=s)); print(f"  sample seed {s} done", flush=True)
    mean = {n: float(np.mean([r[n] for r in runs])) for n in NAMES}; sd = {n: float(np.std([r[n] for r in runs], ddof=1)) for n in NAMES}
    tol = {n: math.sqrt(tol0[n] ** 2 + (2 * sd[n]) ** 2) for n in NAMES}; ok = {n: abs(mean[n] - ref[n]) <= tol[n] for n in NAMES}
    OUT["H2"] = dict(battery=mean, sd=sd, tol=tol, passed=ok, score=sum(ok.values()), verdict="regenerates" if sum(ok.values()) >= 11 else "does not regenerate")
    print(f"H2 battery {sum(ok.values())}/12 -> {OUT['H2']['verdict']}")
    for n in NAMES: print(f"  {n:20s} M_var sample {mean[n]:8.3f}  VMS own {ref[n]:8.3f}  tol {tol[n]:.3f} {'' if ok[n] else 'FAIL'}")
    json.dump(OUT, open(D / "out_procedure_coder.json", "w"), indent=1)
