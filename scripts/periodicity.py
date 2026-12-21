"""Pre-registered (NOTES 2026-11-23, Casey request): periodicity and spaced-correlation study.
Letters (T0/T1, with/without space) and words: lag-k match rate (k=1..4097, exact, GPU), MI, periodogram; detrended comb statistic;
line-structure nulls (N1 slot, N2 line shuffle, N3 within-line); planted Vigenere / word codebook / Rugg-like table power;
natural + verse + generator comparisons; independent check of Gemini's Currier-B even/odd claim.
Parts: dry | vms | planted_L | planted_W | compare | gemini | merge   -> data/out_periodicity_<part>.json, merged to data/out_periodicity.json"""
import sys, json, time, random, pathlib, collections, zlib
import numpy as np
import torch
from scipy.ndimage import median_filter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; G = pathlib.Path("-gemini/collab/gemini")
sys.path[:0] = [str(G), str(R / "scripts"), str(R)]
DEV = torch.device("cuda")
K = 4097; KWL = {"L": 64, "W": 15}; PMAX = 512; MIK = 1024
T1 = ["cth", "ckh", "cph", "cfh", "ch", "sh"]
import os; DUTY = float(os.environ.get("DUTY", "0.5"))                                     # GPU duty cycle cap (sleep as long as we computed)

def throttle(t0):
    torch.cuda.synchronize(); dt = time.time() - t0; time.sleep(dt * (1 - DUTY) / DUTY)

# ---------------------------------------------------------------- texts: pages -> lines -> tokens (None = UNK placeholder)
def vms_pages(filt, uncertain_space_is_space=True):
    from vms.ivtff import parse
    P = collections.OrderedDict()
    for l in parse(R / "data/raw/ZL3b-n.txt", uncertain_space_is_space):
        if not l.ltype.startswith("P") or not l.words or not filt(l.props): continue
        P.setdefault(l.page, []).append([None if ("?" in w or "*" in w) else w for w in l.words])
    return list(P.values())
SUBSETS = {"all": lambda p: True, "A": lambda p: p.get("L") == "A", "B": lambda p: p.get("L") == "B",
           "H1": lambda p: p.get("H") == "1", "H2": lambda p: p.get("H") == "2", "H3": lambda p: p.get("H") == "3"}
def template(pages): return [[len(l) for l in pg] for pg in pages]
def lay(words, tmpl):
    out, i = [], 0
    for pg in tmpl:
        P = []
        for n in pg:
            if i >= len(words): break
            P.append(list(words[i:i + n])); i += n
        if P: out.append(P)
        if i >= len(words): break
    return out
def halves(pages): return pages[0::2], pages[1::2]
def nwords(pages): return sum(len(l) for p in pages for l in p)

def glyphs(w, inv):
    if inv == "T0": return list(w)
    out, i = [], 0
    while i < len(w):
        for u in T1:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return out

# ---------------------------------------------------------------- structure + nulls
class Text:
    def __init__(self, pages, kind, inv="T0", space=False, mi_top=63):
        self.kind = kind; toks = [t for p in pages for l in p for t in l]; n = len(toks); self.n = n
        self.page = np.array([pi for pi, p in enumerate(pages) for l in p for t in l]); li, pos = [], []
        g = 0
        for p in pages:
            for l in p:
                L = len(l)
                for j in range(L): li.append(g); pos.append(3 if L == 1 else 0 if j == 0 else 2 if j == L - 1 else 1)
                g += 1
        self.line = np.array(li); self.pos = np.array(pos); self.nlines = g
        self.lstart = np.r_[0, np.cumsum(np.bincount(self.line, minlength=g))[:-1]]; self.llen = np.bincount(self.line, minlength=g)
        self.lpage = self.page[self.lstart]
        cnt = collections.Counter(t for t in toks if t is not None)
        if kind == "W":
            ix = {w: i for i, (w, _) in enumerate(cnt.most_common())}; u = 0; ids = []
            for t in toks:
                if t is None: u += 1; ids.append(-u)
                else: ids.append(ix[t])
            self.flat = np.array(ids, dtype=np.int32); self.wst = np.arange(n); self.wln = np.ones(n, dtype=np.int64)
            self.cls = np.where(self.flat < 0, -1, np.minimum(self.flat, mi_top)).astype(np.int32); self.ncls = mi_top + 1
        else:
            gc = collections.Counter(g for t in toks if t is not None for g in glyphs(t, inv)); gx = {g: i for i, (g, _) in enumerate(gc.most_common())}
            SP = len(gx); flat, cls, st, ln = [], [], [], []; u = 0
            for t in toks:
                gs = glyphs(t, inv) if t is not None else None
                st.append(len(flat))
                if gs is None: gs = ["?"]  # wholly-unknown word: one UNK glyph
                for gl in gs:
                    if gl in ("?", "*") or gl not in gx: u += 1; flat.append(-u); cls.append(-1)
                    else: flat.append(gx[gl]); cls.append(gx[gl])
                if space: flat.append(SP); cls.append(SP)
                ln.append(len(flat) - st[-1])
            self.flat = np.array(flat, dtype=np.int32); self.cls = np.array(cls, dtype=np.int32); self.ncls = SP + (1 if space else 0)
            self.wst = np.array(st); self.wln = np.array(ln)
        self.g1 = self.page * 4 + self.pos; self.o1 = np.argsort(self.g1, kind="stable")
        self.g3 = np.where(self.pos == 1, self.line, self.nlines + np.arange(n)); self.o3 = np.argsort(self.g3, kind="stable")
        self.g0 = self.page; self.o0 = np.argsort(self.g0, kind="stable")
    def order(self, null, rng):
        """returns (word order: slot i gets word order[i], line id per slot)"""
        if null == "obs": return np.arange(self.n), self.line
        if null == "N2":
            lo = np.lexsort((rng.random(self.nlines), self.lpage)); st, ln = self.lstart[lo], self.llen[lo]
            ordr = rcat(st, ln); return ordr, self.line[ordr]
        g, o = {"N0": (self.g0, self.o0), "N1": (self.g1, self.o1), "N3": (self.g3, self.o3)}[null]
        perm = np.lexsort((rng.random(self.n), g)); ordr = np.empty(self.n, dtype=np.int64); ordr[o] = perm
        return ordr, self.line
    def stream(self, ordr, lid):
        if self.kind == "W": return self.flat[ordr], self.cls[ordr], lid
        ix = rcat(self.wst[ordr], self.wln[ordr]); return self.flat[ix], self.cls[ix], np.repeat(lid, self.wln[ordr])
def rcat(starts, lens):
    tot = int(lens.sum()); cs = np.cumsum(lens) - lens
    return np.repeat(starts - cs, lens) + np.arange(tot)

# ---------------------------------------------------------------- GPU statistics
def ioc(X, LID, K, kwl):
    """X, LID: (b, N) int32 on GPU. returns running match rate (b, K) and within-line match rate (b, kwl)."""
    b, N = X.shape; c = torch.zeros(b, K, device=DEV); wm = torch.zeros(b, kwl, device=DEV); wp = torch.zeros(b, kwl, device=DEV)
    for k in range(1, K + 1):
        eq = X[:, :-k] == X[:, k:]; c[:, k - 1] = eq.sum(1)
        if k <= kwl:
            s = LID[:, :-k] == LID[:, k:]; wm[:, k - 1] = (eq & s).sum(1); wp[:, k - 1] = s.sum(1)
    den = torch.tensor([N - k for k in range(1, K + 1)], device=DEV, dtype=torch.float32)
    return (c / den).cpu().numpy(), (wm / wp.clamp(min=1)).cpu().numpy()
def mi(C, V, K):
    b, N = C.shape; out = torch.zeros(b, K, device=DEV, dtype=torch.float64); off = (torch.arange(b, device=DEV) * V * V)[:, None]
    for k in range(1, K + 1):
        a, c = C[:, :-k], C[:, k:]; v = (a >= 0) & (c >= 0); code = (off + a.long() * V + c.long())[v]
        J = torch.bincount(code, minlength=b * V * V).view(b, V, V).double(); n = J.sum((1, 2), keepdim=True)
        P = J / n; pa = P.sum(2, keepdim=True); pb = P.sum(1, keepdim=True)
        out[:, k - 1] = torch.where(P > 0, P * torch.log2(P / (pa * pb).clamp(min=1e-300)), torch.zeros_like(P)).sum((1, 2))
    return out.cpu().numpy()
def spectrum(C, V):
    b, N = C.shape; lo, hi = int(np.ceil(N / PMAX)), N // 2; S = torch.zeros(b, hi - lo + 1, device=DEV)
    for s in range(V):
        x = (C == s).float(); x = x - x.mean(1, keepdim=True); F = torch.fft.rfft(x, dim=1)[:, lo:hi + 1]; S += F.real ** 2 + F.imag ** 2
    return torch.log(S / N).cpu().numpy(), N / np.arange(lo, hi + 1)

# ---------------------------------------------------------------- comb / spike summaries
def comb_idx(Kmax, ps, M0=16, mmin=1):
    rows = []
    for p in ps:
        M = min(M0, (Kmax - 1) // p); rows.append([m * p for m in range(mmin, M + 1)] if M >= mmin else [])
    return rows
def comb(e, rows):
    """e: (b, K) excess with e[:, k-1] = lag k. returns (b, len(rows))"""
    out = np.full((e.shape[0], len(rows)), np.nan)
    for j, ks in enumerate(rows):
        if ks: ks = np.array(ks); out[:, j] = (e[:, ks - 1] - 0.5 * (e[:, ks - 2] + e[:, ks])).mean(1)
    return out
class NullTest:
    """obs (K,), reps (B, K) of a lag curve. comb over ps; family-wise and pointwise p."""
    def __init__(self, obs, reps, ps, Kmax, M0=16):
        mu = reps.mean(0); self.e_obs = obs - mu; self.e_rep = reps - mu; self.ps = np.array(ps)
        c_obs = comb(self.e_obs[None], comb_idx(Kmax, ps, M0))[0]; c_rep = comb(self.e_rep, comb_idx(Kmax, ps, M0))
        h_obs = comb(self.e_obs[None], comb_idx(Kmax, ps, M0, 2))[0]; h_rep = comb(self.e_rep, comb_idx(Kmax, ps, M0, 2))
        sd = c_rep.std(0, ddof=1); sd[sd == 0] = np.nan; self.z = c_obs / sd; zr = c_rep / sd; self.B = len(reps)
        self.maxr = np.nanmax(zr, 1); self.pfw = (1 + (self.maxr[None, :] >= self.z[:, None]).sum(1)) / (self.B + 1)
        self.ppt = (1 + (c_rep >= c_obs[None]).sum(0)) / (self.B + 1)
        self.hp = np.where(np.isnan(h_obs), np.nan, (1 + (h_rep >= h_obs[None]).sum(0)) / (self.B + 1))
        self.c_obs = c_obs
    def at(self, p):
        j = int(np.where(self.ps == p)[0][0]); return dict(z=fl(self.z[j]), pfw=fl(self.pfw[j]), ppt=fl(self.ppt[j]), harm_p=fl(self.hp[j]), delta=fl(self.c_obs[j]))
    def summary(self, top=5):
        j = np.argsort(-np.nan_to_num(self.z, nan=-1e9))[:top]
        return dict(max_z=fl(np.nanmax(self.z)), p_fw=fl(self.pfw[j[0]]), q99_null_max=fl(np.quantile(self.maxr, 0.99)),
                    top=[dict(p=int(self.ps[i]), z=fl(self.z[i]), pfw=fl(self.pfw[i]), harm_p=fl(self.hp[i])) for i in j])
def spike(obs, reps, top=3):
    mu = reps.mean(0); sd = reps.std(0, ddof=1); sd[sd == 0] = np.nan
    z = (obs - mu) / sd; zr = (reps - mu) / sd
    d = z - median_filter(np.nan_to_num(z), 17, mode="nearest"); dr = zr - median_filter(np.nan_to_num(zr), (1, 17), mode="nearest")
    mr = np.nanmax(dr, 1); j = np.argsort(-np.nan_to_num(d, nan=-1e9))[:top]
    return dict(max=fl(np.nanmax(d)), top=[dict(k=int(i + 1), dz=fl(d[i]), pfw=fl((1 + (mr >= d[i]).sum()) / (len(reps) + 1))) for i in j])
def fl(x): return None if x is None or not np.isfinite(x) else round(float(x), 5)

# ---------------------------------------------------------------- one text: run obs + nulls
def curves(T, null, B, seed, want=("ioc",), chunk=None):
    """returns dict of arrays: ioc (B,K), wl (B,kwl), mi (B,MIK), spec (B,F)"""
    rng = np.random.default_rng(seed); kwl = KWL[T.kind]; out = collections.defaultdict(list)
    chunk = chunk or (25 if T.kind == "L" else 100); nrep = 1 if null == "obs" else B
    for c0 in range(0, nrep, chunk):
        X, Cc, Ld = [], [], []
        for _ in range(min(chunk, nrep - c0)):
            x, cl, ld = T.stream(*T.order(null, rng)); X.append(x); Cc.append(cl); Ld.append(ld)
        t0 = time.time()
        Xg = torch.from_numpy(np.stack(X)).to(DEV); Lg = torch.from_numpy(np.stack(Ld).astype(np.int32)).to(DEV)
        if "ioc" in want:
            a, w = ioc(Xg, Lg, K, kwl); out["ioc"].append(a); out["wl"].append(w)
        Cg = torch.from_numpy(np.stack(Cc)).to(DEV)
        if "mi" in want: out["mi"].append(mi(Cg, T.ncls, MIK))
        if "spec" in want:
            s, per = spectrum(Cg, T.ncls); out["spec"].append(s); out["per"] = per
        del Xg, Lg, Cg; throttle(t0)
    return {k: (np.concatenate(v) if k != "per" else v) for k, v in out.items()}
PS_RUN = list(range(2, PMAX + 1)); PS_WL = {"L": list(range(2, 33)), "W": list(range(2, 7))}
def run_text(T, nulls_run=("N1", "N2"), nulls_wl=("N1", "N3"), B=200, seed=0, want=("ioc",)):
    """full summary for one stream. returns (summary dict, tests dict for claim logic)"""
    ob = curves(T, "obs", 1, seed, want); res = {"n_tokens": T.n, "n_symbols": int(len(T.stream(*T.order("obs", None))[0])) if T.kind == "L" else T.n}
    res["ioc_k1_16"] = [fl(x) for x in ob["ioc"][0, :16]]; tests = {}
    for nl in sorted(set(nulls_run) | set(nulls_wl)):
        cv = curves(T, nl, B, seed + {"N0": 0, "N1": 101, "N2": 202, "N3": 303}[nl], want); r = {}
        if nl in nulls_run:
            t = NullTest(ob["ioc"][0], cv["ioc"], PS_RUN, K); tests[("run", nl)] = t; r["comb"] = t.summary(); r["spike"] = spike(ob["ioc"][0], cv["ioc"])
            r["e_k1_16"] = [fl(x) for x in t.e_obs[:16]]
            if "mi" in want:
                tm = NullTest(ob["mi"][0], cv["mi"], list(range(2, 129)), MIK); r["mi_comb"] = tm.summary(3); r["mi_spike"] = spike(ob["mi"][0], cv["mi"])
                r["mi_excess_k1_8"] = [fl(x) for x in tm.e_obs[:8]]
            if "spec" in want:
                so, sr = ob["spec"][0], cv["spec"]; mu, sd = sr.mean(0), sr.std(0, ddof=1); z = (so - mu) / sd; mr = ((sr - mu) / sd).max(1)
                j = np.argsort(-z)[:5]; r["spec"] = dict(max_z=fl(z.max()), p_fw=fl((1 + (mr >= z.max()).sum()) / (B + 1)),
                                                         top=[dict(period=fl(cv["per"][i]), z=fl(z[i]), pfw=fl((1 + (mr >= z[i]).sum()) / (B + 1))) for i in j])
        if nl in nulls_wl:
            t = NullTest(ob["wl"][0], cv["wl"], PS_WL[T.kind], KWL[T.kind], M0=8); tests[("wl", nl)] = t; r["wl_comb"] = t.summary(3)
        res[nl] = r
    return res, tests
def candidates(tests, mode, nulls, alpha=0.01):
    t1, t2 = tests[(mode, nulls[0])], tests[(mode, nulls[1])]
    return [int(p) for j, p in enumerate(t1.ps) if t1.pfw[j] <= alpha and t2.pfw[j] <= alpha and (np.isnan(t1.hp[j]) or (t1.hp[j] <= 0.05 and t2.hp[j] <= 0.05))]
def half_check(pages, mk, ps, mode, nulls, B=100, seed=0):
    """pointwise p at periods ps in both halves under both nulls; True if all <= 0.05"""
    out = {}
    for hi, hp in enumerate(halves(pages)):
        T = mk(hp); _, tests = run_text(T, nulls if mode == "run" else (), nulls if mode == "wl" else (), B=B, seed=seed + 7 * hi)
        for p in ps:
            for nl in nulls: out.setdefault(p, []).append(tests[(mode, nl)].at(p)["ppt"])
    return {p: dict(ppt=v, ok=bool(all(x <= 0.05 for x in v))) for p, v in out.items()}
def full_claims(pages, mk, res_tests, B_half=100, seed=0):
    out = {}
    for mode, nulls in (("run", ("N1", "N2")), ("wl", ("N1", "N3"))):
        c = candidates(res_tests, mode, nulls); h = half_check(pages, mk, c, mode, nulls, B_half, seed) if c else {}
        out[mode] = dict(candidates=c, halves={str(p): v for p, v in h.items()}, claimed=[p for p in c if h[p]["ok"]])
    return out

# ---------------------------------------------------------------- planted controls
def latin_words():
    from ivtff_parser import load_comparison_corpora
    C = load_comparison_corpora(min_tokens=20000); return {k: C[k][1] for k in ("bible:Latin", "bible:Italian", "med:lat_med_herbal", "med:gmh", "genre:eng_simples", "med:heb_med")}
AZ = "abcdefghijklmnopqrstuvwxyz"
def vigenere(pages, p, variant, rng):
    key = rng.integers(1, 26, size=p); out = []; ki = 0
    for pg in pages:
        P = []
        for l in pg:
            if variant == "line": ki = 0
            L = []
            for w in l:
                s = []
                for ch in w:
                    k = key[ki % p]
                    if variant == "partial" and rng.random() >= 0.3: k = 0
                    s.append(AZ[(AZ.index(ch) + k) % 26])
                    if variant == "slip" and rng.random() < 0.01: ki += 0 if rng.random() < 0.5 else 2
                    else: ki += 1
                L.append("".join(s))
            P.append(L)
        out.append(P)
    return out
def codebook(pages, p, variant, rng):
    vocab = sorted({w for pg in pages for l in pg for w in l}); ix = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
    books = [rng.permutation(V) for _ in range(p)]; out = []; ph = 0
    for pg in pages:
        P = []
        for l in pg:
            if variant == "line": ph = 0
            L = []
            for w in l:
                if variant == "partial" and rng.random() >= 0.3: L.append(w)
                else: L.append(vocab[books[ph % p][ix[w]]])
                if variant == "slip" and rng.random() < 0.02: ph += 0 if rng.random() < 0.5 else 2
                else: ph += 1
            P.append(L)
        out.append(P)
    return out
def table(pages, P_, s, rng):
    toks = [w for pg in pages for l in pg for w in l if w is not None]; c = collections.Counter(toks); ws = list(c); pr = np.array([c[w] for w in ws], float); pr /= pr.sum()
    cells = [ws[i] for i in rng.choice(len(ws), size=P_, p=pr)]; out = []; t = 0
    for pg in pages:
        Q = []
        for l in pg:
            L = []
            for w in l:
                L.append(cells[t % P_] if rng.random() < s else w); t += 1
            Q.append(L)
        out.append(Q)
    return out
def clean_az(words): return [w for w in ("".join(ch for ch in x if ch in AZ) for x in words) if w]
def power_job(job):
    """one planted replicate -> detection at the planted period (rules 1-3)"""
    kind, variant, p, size, rep = job; rng = np.random.default_rng(zlib.crc32(repr(job).encode())); seed = int(rng.integers(1e9))
    tmpl = TMPL[size]; nw = sum(map(sum, tmpl))
    if kind in ("vig", "code"):
        src = SRC_LAT; off = int(rng.integers(0, len(src) - nw - 1)); pages = lay(src[off:off + nw], tmpl)
        pages = vigenere(pages, p, variant, rng) if kind == "vig" else codebook(pages, p, variant, rng)
        mk = (lambda pg: Text(pg, "L", "T0", False)) if kind == "vig" else (lambda pg: Text(pg, "W"))
    else:
        pages = table(VMSP[size], p, variant, rng); mk = lambda pg: Text(pg, "W")
    mode = "wl" if variant == "line" else "run"; nulls = ("N1", "N3") if mode == "wl" else ("N1", "N2")
    res, tests = run_text(mk(pages), nulls if mode == "run" else (), nulls if mode == "wl" else (), B=100, seed=seed)
    a = {nl: tests[(mode, nl)].at(p) for nl in nulls}
    r12 = all(a[nl]["pfw"] <= 0.01 for nl in nulls) and all(a[nl]["harm_p"] is None or a[nl]["harm_p"] <= 0.05 for nl in nulls)
    h = half_check(pages, mk, [p], mode, nulls, 100, seed)[p] if r12 else None
    return dict(job=list(job), at=a, rule12=bool(r12), halves=h, detected=bool(r12 and h["ok"]),
                maxz={nl: tests[(mode, nl)].summary(1)["top"][0] for nl in nulls})

def setup_planted():
    global TMPL, VMSP, SRC_LAT
    VMSP = {"A": vms_pages(SUBSETS["A"]), "B": vms_pages(SUBSETS["B"])}; TMPL = {k: template(v) for k, v in VMSP.items()}
    SRC_LAT = clean_az(latin_words()["bible:Latin"])

# ---------------------------------------------------------------- Gemini even/odd (part G)
def gem_pages(lang_filter, split=True, merge=False):
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = parse_ivtff(RAW_DIR / "ZL3b-n.txt", split_uncertain_space=split); out = []
    if merge: from phase8a_k2_and_vocalism import merge_micro_gaps_in_line
    for f in ZL:
        if not lang_filter(f): continue
        ls = [l.words for l in f.loci if l.locus_type == "P" and l.words]
        if merge: ls = [merge_micro_gaps_in_line(l) for l in ls]
        if sum(map(len, ls)) >= 40: out.append(ls)
    return out
def gem_test(pages, B=1000, seed=42, transform=None, nulls=("N0", "N1", "N3", "N2"), KG=20, extra=False):
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cdist
    T = Text(pages, "W"); toks = [w for p in pages for l in p for w in l]
    ix = {}; tl = []
    for w in toks:
        if w not in ix: ix[w] = len(ix); tl.append(w)
    wid = np.array([ix[w] for w in toks]); tr = [transform(w) if transform else w for w in tl]
    ux = {}; tid = np.array([ux.setdefault(t, len(ux)) for t in tr]); ut = list(ux)
    Dm = cdist(ut, ut, scorer=Levenshtein.distance, workers=8, dtype=np.int32).astype(np.float32)
    ml = np.array([max(1, len(t)) for t in ut], np.float32); Dm = Dm / np.maximum(ml[:, None], ml[None, :])
    Dg = torch.from_numpy(Dm).to(DEV); seqt = tid[wid]          # transformed-type id per token
    pg = T.page
    def dk(order_list):
        X = torch.from_numpy(np.stack([seqt[o] for o in order_list])).to(DEV); P = torch.from_numpy(pg).to(DEV); out = torch.zeros(len(order_list), KG, device=DEV)
        ex = torch.zeros_like(out)
        for k in range(1, KG + 1):
            a, b = X[:, :-k], X[:, k:]; same = (P[:-k] == P[k:])[None]; ne = (a != b) & same
            out[:, k - 1] = (Dg[a, b] * ne).sum(1) / ne.sum(1); ex[:, k - 1] = ((a == b) & same).sum(1) / same.sum(1)
        return out.cpu().numpy(), ex.cpu().numpy()
    obs, ex_obs = dk([np.arange(T.n)]); res = {"n_words": T.n, "n_pages": len(pages), "d_obs": [fl(x) for x in obs[0]]}; rng = np.random.default_rng(seed)
    C = lambda d: dict(C_main=d[:, [2, 4, 6, 8]].mean(1) - d[:, [1, 3, 5, 7]].mean(1), C_osc=d[:, [2, 4, 6]].mean(1) - d[:, [3, 5, 7]].mean(1),
                       C_k2=0.5 * (d[:, 0] + d[:, 2]) - d[:, 1], Q10=d[:, [6, 7]].mean(1) - d[:, [8, 9]].mean(1))
    co = C(obs)
    for nl in nulls:
        reps, exr = [], []
        for c0 in range(0, B, 100):
            r, e = dk([T.order(nl, rng)[0] for _ in range(min(100, B - c0))]); reps.append(r); exr.append(e)
        reps = np.concatenate(reps); exr = np.concatenate(exr); cr = C(reps); mu = reps.mean(0)
        res[nl] = dict(diff=[fl(x) for x in obs[0] - mu], z=[fl(x) for x in (obs[0] - mu) / reps.std(0, ddof=1)],
                       exact_diff=[fl(x) for x in ex_obs[0] - exr.mean(0)],
                       **{c: dict(obs=fl(co[c][0]), excess=fl(co[c][0] - cr[c].mean()), p=fl((1 + (cr[c] >= co[c][0]).sum()) / (B + 1))) for c in co})
    if extra:      # k=10 anatomy, against N0 and N1
        res["k10"] = k10_anatomy(T, seqt, Dg, rng)
    return res
def k10_anatomy(T, seqt, Dg, rng, B=200):
    """same-column cross-line pairs vs other cross-line pairs at the same lag; lag of min excess d by origin-line length (vs N0)."""
    n = T.n; pos_in_line = np.arange(n) - T.lstart[T.line]; L = T.llen[T.line]
    def d_pairs(seq, k, mask):
        a, b = seq[:-k][mask], seq[k:][mask]; ne = a != b; return float(Dg[torch.from_numpy(a[ne]).to(DEV), torch.from_numpy(b[ne]).to(DEV)].mean()) if ne.any() else np.nan
    out = {}
    for k in (8, 9, 10, 11):
        same_page = T.page[:-k] == T.page[k:]; nxt = (T.line[k:] == T.line[:-k] + 1) & same_page
        col = nxt & (pos_in_line[k:] == pos_in_line[:-k]); oth = nxt & ~col
        o = d_pairs(seqt, k, col) - d_pairs(seqt, k, oth); nr = []
        for _ in range(B):
            s = seqt[T.order("N1", rng)[0]]; nr.append(d_pairs(s, k, col) - d_pairs(s, k, oth))
        nr = np.array(nr); out[f"col_minus_other_k{k}"] = dict(obs=fl(o), null_mean=fl(nr.mean()), p_lower=fl((1 + (nr <= o).sum()) / (B + 1)), n_col=int(col.sum()))
    bins = {"<=8": (0, 8), "9-10": (9, 10), ">=11": (11, 99)}; ks = list(range(4, 17)); prof = {}
    nulls = [seqt[T.order("N0", rng)[0]] for _ in range(100)]
    for bn, (lo, hi) in bins.items():
        om = (L >= lo) & (L <= hi); row = []
        for k in ks:
            m = om[:-k] & (T.page[:-k] == T.page[k:]); row.append(d_pairs(seqt, k, m) - np.mean([d_pairs(s, k, m) for s in nulls[:30]]))
        prof[bn] = dict(excess=[fl(x) for x in row], argmin_k=int(ks[int(np.nanargmin(row))]), n_origin=int(om.sum()))
    out["by_origin_len_vs_N0"] = prof; return out

# ---------------------------------------------------------------- parts
def save(part, obj): json.dump(obj, open(D / f"out_periodicity_{part}.json", "w"), indent=1)
def mkL(inv, space): return lambda pg: Text(pg, "L", inv, space)
def mkW(pg): return Text(pg, "W")
STREAMS = {"W": mkW, "T0-N": mkL("T0", False), "T1-N": mkL("T1", False), "T0-S": mkL("T0", True), "T1-S": mkL("T1", True)}
def part_vms():
    out = {}
    for sub in ("all", "B", "A", "H1", "H2", "H3"):
        pages = vms_pages(SUBSETS[sub]); out[sub] = {"n_words": nwords(pages), "n_pages": len(pages)}
        for sn, mk in STREAMS.items():
            t0 = time.time(); want = ("ioc", "mi", "spec") if sub in ("all", "A", "B") else ("ioc",)
            res, tests = run_text(mk(pages), B=200, seed=11, want=want); res["claims"] = full_claims(pages, mk, tests, 100, seed=13)
            if sub == "all" and sn == "T1-N": res["L3_note"] = "not run (descriptive only; dropped for time)"
            out[sub][sn] = res; save("vms", out)
            print(sub, sn, f"{time.time() - t0:.0f}s", "run cand", res["claims"]["run"]["candidates"][:8], "claimed", res["claims"]["run"]["claimed"],
                  "| wl cand", res["claims"]["wl"]["candidates"], "claimed", res["claims"]["wl"]["claimed"],
                  "| N1 maxz", res["N1"]["comb"]["max_z"], res["N1"]["comb"]["top"][0], flush=True)
def part_compare():
    import verse_lines as VL
    W = latin_words(); tm = template(vms_pages(SUBSETS["all"])); texts = {}
    for k in ("med:lat_med_herbal", "bible:Latin", "bible:Italian", "med:gmh", "genre:eng_simples", "med:heb_med"): texts["prose:" + k] = lay(W[k][:40000], tm)
    for k in ("Dante (it)", "Wolfram (gmh)"):
        L = VL.lines_of(VL.SRC[k], 35000); texts["verse:" + k] = [L[i:i + 18] for i in range(0, len(L), 18)]
    L = [l.split() for l in open(D / "timm_port/page_seed1_35k.txt") if not l.startswith("#") and l.strip()]; texts["gen:Timm page s1"] = [L[i:i + 18] for i in range(0, len(L), 18)]
    import p3_ruler as P3; P3.setup()
    sp, _ = P3.GEN.generate_workshop_manuscript(P3.PF[1::2], P3.OBS, copy_prob=0.44, mutate_prob=0.9, lag1_exact_avoid=1.0, seed=42)
    texts["gen:Gemini"] = [ls for _, _, ls in sp if ls]
    out = {}
    for nm, pages in texts.items():
        out[nm] = {"n_words": nwords(pages)}
        for sn in ("W", "T0-N", "T0-S"):
            t0 = time.time(); mk = STREAMS[sn]; res, tests = run_text(mk(pages), B=100, seed=21, want=("ioc", "mi", "spec")); res["claims"] = full_claims(pages, mk, tests, 100, seed=23)
            out[nm][sn] = res; save("compare", out)
            print(nm, sn, f"{time.time() - t0:.0f}s", "run cand", res["claims"]["run"]["candidates"][:8], "claimed", res["claims"]["run"]["claimed"],
                  "| wl claimed", res["claims"]["wl"]["claimed"], "| N1 top", res["N1"]["comb"]["top"][0], flush=True)
def part_planted(which, sizes=("A", "B"), reps=20, only_p=None):
    setup_planted(); jobs = []
    if which == "L":
        for v in ("full", "partial", "slip", "line"):
            for p in (3, 5, 7, 11, 17, 26, 40):
                if v == "line" and p > 17: continue
                jobs += [("vig", v, p, s, r) for s in sizes for r in range(reps)]
    else:
        for v in ("full", "partial", "slip", "line"):
            for p in (2, 3, 4, 6, 9, 14, 22, 35):
                if v == "line" and p > 6: continue
                jobs += [("code", v, p, s, r) for s in sizes for r in range(reps)]
        for s_ in (0.2, 0.05):
            jobs += [("table", s_, P_, s, r) for P_ in (6, 12, 25, 50, 100, 200) for s in sizes for r in range(reps)]
    if only_p: jobs = [j for j in jobs if j[2] in only_p]
    rows = []; t0 = time.time()
    for i, j in enumerate(jobs):
        rows.append(power_job(j))
        if i % 20 == 19 or i == len(jobs) - 1:
            save(f"planted_{which}", dict(rows=rows, power=power_table(rows))); print(i + 1, "/", len(jobs), f"{time.time() - t0:.0f}s", j, rows[-1]["detected"], flush=True)
def power_table(rows):
    t = collections.defaultdict(list)
    for r in rows: k, v, p, s, _ = r["job"]; t[f"{k}|{v}|{p}|{s}"].append(r["detected"])
    return {k: dict(power=round(float(np.mean(v)), 3), n=len(v)) for k, v in t.items()}
def part_gemini():
    out = {}
    from phase5a_ciphers_and_k2 import lag_profile_and_spectrum
    from ivtff_parser import RAW_DIR, parse_ivtff
    ZL = parse_ivtff(RAW_DIR / "ZL3b-n.txt")
    for lang in "AB":
        pg = [(f.folio_id, f.section, [l.words for l in f.loci if l.locus_type == "P" and l.words]) for f in ZL if f.language == lang]
        r = lag_profile_and_spectrum([p for p in pg if p[2]], max_lag=10, n_shuffles=25, seed=42); out[f"G0_gemini_code_{lang}"] = [r["lags"][f"k{k}"]["diff_dist"] for k in range(1, 11)]
        print("Gemini code", lang, out[f"G0_gemini_code_{lang}"], flush=True)
    save("gemini", out)
    isA = lambda f: f.language == "A"; isB = lambda f: f.language == "B"
    def g1(w):
        g = glyphs(w, "T1"); return "".join(g[1:-1]) if len(g) > 2 else ""
    def ge(w):
        g = glyphs(w, "T1"); return g[0] + "|" + g[-1]
    runs = [("B", dict(pg=(isB,), extra=True)), ("A", dict(pg=(isA,))), ("all", dict(pg=(lambda f: True,))),
            ("H2", dict(pg=(lambda f: f.hand == "2",))), ("H3", dict(pg=(lambda f: f.hand == "3" and f.language == "B",))),
            ("B_masked", dict(pg=(isB,), transform=g1)), ("B_edges", dict(pg=(isB,), transform=ge)),
            ("B_merged_parse", dict(pg=(isB, False))), ("B_gemini_microgap_merge", dict(pg=(isB, True, True))),
            ("A_masked", dict(pg=(isA,), transform=g1)), ("A_edges", dict(pg=(isA,), transform=ge))]
    for nm, a in runs:
        t0 = time.time(); r = gem_test(gem_pages(*a["pg"]), transform=a.get("transform"), extra=a.get("extra", False)); out[nm] = r; save("gemini", out)
        print(nm, f"{time.time() - t0:.0f}s", "N0 diff k1-10", r["N0"]["diff"][:10], "| C_main/osc/k2/Q10 p N0", [r["N0"][c]["p"] for c in ("C_main", "C_osc", "C_k2", "Q10")],
              "N1", [r["N1"][c]["p"] for c in ("C_main", "C_osc", "C_k2", "Q10")], "N3", [r["N3"][c]["p"] for c in ("C_main", "C_osc", "C_k2", "Q10")], flush=True)
    # power for "absent in A": B page subsets at A's word count, N1 only
    Bp = gem_pages(isB); nA = out["A"]["n_words"]; rng = random.Random(5); sub = []
    for d in range(20):
        idx = list(range(len(Bp))); rng.shuffle(idx); pk, n = [], 0
        for i in idx:
            if n >= nA: break
            pk.append(i); n += sum(map(len, Bp[i]))
        r = gem_test([Bp[i] for i in sorted(pk)], B=200, seed=100 + d, nulls=("N1",)); sub.append({c: r["N1"][c] for c in ("C_main", "C_osc", "C_k2", "Q10")})
    out["B_subsamples_at_A_size"] = sub; save("gemini", out); print("subsamples done", flush=True)
def part_dry():
    """timing dry run: planted + one natural text only (no VMS analysis; VMS used only as a line template)"""
    setup_planted(); t0 = time.time(); r = power_job(("vig", "full", 7, "B", 0)); print("vig full p7 B:", f"{time.time() - t0:.0f}s", r["detected"], r["at"], flush=True)
    t0 = time.time(); r = power_job(("code", "full", 4, "A", 0)); print("code full p4 A:", f"{time.time() - t0:.0f}s", r["detected"], r["at"], flush=True)
    t0 = time.time(); r = power_job(("table", 0.05, 50, "A", 0)); print("table .05 P50 A:", f"{time.time() - t0:.0f}s", r["detected"], r["at"], flush=True)
    t0 = time.time(); r = power_job(("vig", "line", 5, "A", 0)); print("vig line p5 A:", f"{time.time() - t0:.0f}s", r["detected"], r["at"], flush=True)
    W = latin_words(); pages = lay(W["bible:Italian"][:35000], template(vms_pages(SUBSETS["all"])))
    for sn in ("W", "T0-N"):
        t0 = time.time(); res, tests = run_text(STREAMS[sn](pages), B=100, seed=1, want=("ioc", "mi", "spec")); print("Italian", sn, f"{time.time() - t0:.0f}s", res["N1"]["comb"], res["N1"].get("spec"), flush=True)
def part_merge():
    out = {}
    for p in ("vms", "compare", "planted_L", "planted_W", "gemini"):
        f = D / f"out_periodicity_{p}.json"
        if f.exists(): out[p] = json.load(open(f))
    json.dump(out, open(D / "out_periodicity.json", "w"), indent=1)
if __name__ == "__main__":
    a = sys.argv[1]
    {"dry": part_dry, "vms": part_vms, "compare": part_compare, "gemini": part_gemini, "merge": part_merge,  # superseded by scripts/periodicity_report.py
     "planted_L": lambda: part_planted("L"), "planted_W": lambda: part_planted("W")}[a]()
