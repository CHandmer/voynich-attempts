"""GPU (torch) implementation of the ga_scheme.py slot-cipher family: batched encoder, key-holder decoding check and the
12-statistic battery, for a whole population at once. Validated against the CPU code by validate() before any use.
Family, inventories, layout, fitness and constraint are imported from ga_scheme so they cannot drift."""
import sys, math, random, pathlib, json, time
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import ga_scheme as GS
dev = torch.device("cuda")
I64 = torch.int64
# ---------------------------------------------------------------- character inventory and component tables
CH = sorted({c for s in GS.PRE + GS.SUF + GS.CORE + GS.LF + GS.LL + GS.NULLS for c in s}) + [" ", "\n"]
CI = {c: i for i, c in enumerate(CH)}; NC = len(CH); SP, NL = CI[" "], CI["\n"]
HP = 1000003; MASK = (1 << 50) - 1
POW = [1]
for _ in range(200): POW.append((POW[-1] * HP) & MASK)
POW_T = torch.tensor(POW, dtype=I64, device=dev)
def table(strs, width):
    ids = torch.full((len(strs), width), -1, dtype=I64); ln = torch.zeros(len(strs), dtype=I64); h = torch.zeros(len(strs), dtype=I64)
    for i, s in enumerate(strs):
        x = 0
        for j, c in enumerate(s): ids[i, j] = CI[c]; x = (x * HP + CI[c] + 1) & MASK
        ln[i] = len(s); h[i] = x
    return ids.to(dev), ln.to(dev), h.to(dev)
TAB = {k: table(v, max(1, max(len(s) for s in v))) for k, v in (("PRE", GS.PRE), ("SUF", GS.SUF), ("CORE", GS.CORE), ("LF", GS.LF), ("LL", GS.LL), ("NULL", GS.NULLS))}
GCLS_LAST = torch.full((NC,), len(GS.GCLS), dtype=I64, device=dev)
for i, x in enumerate(GS.GCLS): GCLS_LAST[CI[x]] = i      # every GCLS entry is one character
PROB_T = torch.tensor(GS.PROB, device=dev); NPROB_T = torch.tensor(GS.NPROB, device=dev)
LMAX = 14
# ---------------------------------------------------------------- plaintext -> chunk streams, per mode
class Plain:
    """chunk streams for every mode; chunk TYPE ids shared across texts built with the same vocab object."""
    def __init__(self, vocab=None): self.vocab = vocab if vocab is not None else {}
    def build(self, words):
        out = {}
        for m, mode in enumerate(GS.MODES):
            ids = []
            for w in words:
                for c in GS.chunks(w, mode):
                    c = "".join(x for x in c if x in GS.LI)[:LMAX]
                    if c: ids.append(self.vocab.setdefault(c, len(self.vocab)))
            out[m] = torch.tensor(ids, dtype=I64, device=dev)
        return out
    def arrays(self):
        """letter arrays per chunk type, both orders: [2, ntype, LMAX] (-1 pad) and lengths."""
        n = len(self.vocab); A = torch.full((2, n, LMAX), -1, dtype=I64); L = torch.zeros(n, dtype=I64)
        for c, i in self.vocab.items():
            L[i] = len(c)
            for j, x in enumerate(c): A[0, i, j] = GS.LI[x]
            for j, x in enumerate(c[::-1]): A[1, i, j] = GS.LI[x]
        return A.to(dev), L.to(dev)
# ---------------------------------------------------------------- layout (own-OCR pages, cycled)
def layout(nslots):
    first, last, line_id, page_id = [], [], [], []; li = pi = 0
    while len(first) < nslots:
        for p in GS.OWN:
            for l in p:
                n = len(l)
                for i in range(n): first.append(i == 0); last.append(i == n - 1); line_id.append(li); page_id.append(pi)
                li += 1
            pi += 1
            if len(first) >= nslots: break
    f = lambda x: torch.tensor(x[:nslots], device=dev)
    return dict(first=f(first), last=f(last), line=f(line_id), page=f(page_id))
# ---------------------------------------------------------------- genome population <-> tensors
KEYS_S = ["mode", "perm", "lf", "lfp", "ll", "llp", "null", "np"]; KEYS_T = ["P", "P2", "S", "M", "Pa", "Sa", "Ma"]
def to_t(pop):
    g = {k: torch.tensor([x[k] for x in pop], dtype=I64, device=dev) for k in KEYS_S + KEYS_T}
    g["ctx"] = torch.tensor([x["ctx"] for x in pop], dtype=torch.bool, device=dev); return g
def from_t(g, i):
    d = {k: int(g[k][i]) for k in KEYS_S}; d.update({k: [int(v) for v in g[k][i]] for k in KEYS_T}); d["ctx"] = [bool(v) for v in g["ctx"][i]]; return d
# ---------------------------------------------------------------- encoder
def encode(g, streams, arr, lay, nslots, gen):
    """returns per-slot: valid mask, null mask, source chunk type (-1 null), word hash, length, first char, last char,
    and a char buffer [B, nslots, W] (only if want_chars)."""
    B = g["mode"].shape[0]; A, L = arr
    # chunk stream per candidate (pad to the longest needed)
    npb = NPROB_T[g["np"]]                                            # [B]
    isnull = torch.rand((B, nslots), generator=gen, device=dev) < npb[:, None]
    k = torch.cumsum(~isnull, 1) - 1                                  # chunk index consumed by each non-null slot
    lens = torch.tensor([streams[m].numel() for m in range(4)], device=dev)[g["mode"]]
    valid = isnull | (k < lens[:, None])
    # exhaustion: CPU stops at the first slot needing a chunk that does not exist
    stop = torch.where((~isnull) & (k >= lens[:, None]), torch.arange(nslots, device=dev)[None, :], nslots).min(1).values
    valid = torch.arange(nslots, device=dev)[None, :] < stop[:, None]
    allst = torch.full((4, max(streams[m].numel() for m in range(4))), 0, dtype=I64, device=dev)
    for m in range(4): allst[m, :streams[m].numel()] = streams[m]
    kk = k.clamp(0, allst.shape[1] - 1); src = allst[g["mode"][:, None], kk]   # [B, S] chunk type
    src = torch.where(isnull, torch.full_like(src, -1), src)
    letters = A[g["perm"][:, None], src.clamp(min=0)]                # [B, S, LMAX]
    n = L[src.clamp(min=0)]                                           # [B, S]
    bidx = torch.arange(B, device=dev)[:, None]
    def pick(tab, alt, lett):
        base = g[tab][bidx.unsqueeze(-1) if lett.dim() == 3 else bidx, lett.clamp(min=0)]
        al = g[alt][bidx.unsqueeze(-1) if lett.dim() == 3 else bidx, lett.clamp(min=0)]
        use = (al >= 0) & (torch.rand(lett.shape, generator=gen, device=dev) < 0.5)
        return torch.where(use, al, base)
    x1 = letters[:, :, 0]; xn = letters.gather(2, (n - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
    core_single = pick("M", "Ma", x1)                                 # n == 1
    pre0 = pick("P", "Pa", x1); suf = pick("S", "Sa", xn)
    # P2 draws use the SAME random stream position semantics as P (alt flag) -- draw separately (homophone randomness is iid)
    pre2 = torch.where((g["Pa"][bidx, x1.clamp(min=0)] >= 0) & (torch.rand(x1.shape, generator=gen, device=dev) < 0.5), g["Pa"][bidx, x1.clamp(min=0)], g["P2"][bidx, x1.clamp(min=0)])
    mid_pos = torch.arange(LMAX, device=dev)[None, None, :]
    midmask = (mid_pos >= 1) & (mid_pos < (n - 1).unsqueeze(-1))     # letters 2..n-1
    mids = pick("M", "Ma", letters)                                   # [B, S, LMAX] core index per letter
    # component hashes/lengths
    def hl(name, idx): _, ln, h = TAB[name]; return h[idx], ln[idx]
    hm, lm = hl("CORE", mids); lm = torch.where(midmask, lm, 0); hm = torch.where(midmask, hm, 0)
    # combine middle hashes left to right
    hmid = torch.zeros((B, nslots), dtype=I64, device=dev); lmid = torch.zeros((B, nslots), dtype=I64, device=dev)
    for j in range(LMAX):
        hmid = torch.where(midmask[:, :, j], (hmid * POW_T[lm[:, :, j]] + hm[:, :, j]) & MASK, hmid); lmid = lmid + lm[:, :, j]
    hs, ls_ = hl("SUF", suf)
    def assemble(pre):
        hp, lp = hl("PRE", pre)
        h = (((hp * POW_T[lmid]) & MASK) + hmid) & MASK; h = ((h * POW_T[ls_]) & MASK) + hs; h = h & MASK; ln = lp + lmid + ls_
        # empty -> CORE[M[x1]] + CORE[M[xn]] (base tables, no homophone)
        a = g["M"][bidx, x1.clamp(min=0)]; b = g["M"][bidx, xn.clamp(min=0)]; ha, la = hl("CORE", a); hb, lb = hl("CORE", b)
        he = (((ha * POW_T[lb]) & MASK) + hb) & MASK
        empty = ln == 0
        h = torch.where(empty, he, h); ln = torch.where(empty, la + lb, ln)
        hc, lc = hl("CORE", core_single)
        single = n == 1
        h = torch.where(single, hc, h); ln = torch.where(single, lc, ln)
        return h, ln, empty
    # null words
    hn, ln_ = hl("NULL", g["null"][:, None].expand(B, nslots))
    first = lay["first"][None, :nslots]; last = lay["last"][None, :nslots]
    dec_f = first & (torch.rand((B, nslots), generator=gen, device=dev) < PROB_T[g["lfp"]][:, None])
    dec_l = last & (torch.rand((B, nslots), generator=gen, device=dev) < PROB_T[g["llp"]][:, None])
    lfh, lfl = hl("LF", g["lf"][:, None].expand(B, nslots)); llh, lll = hl("LL", g["ll"][:, None].expand(B, nslots))
    # last character of a word (needed for the context switch): decided by ll decoration, else suffix, else last middle core, else prefix/empty/single cases
    def lastchar(pre, empty):
        ids_s, ln_s, _ = TAB["SUF"]; ids_c, ln_c, _ = TAB["CORE"]; ids_p, ln_p, _ = TAB["PRE"]; ids_ll, ln_ll, _ = TAB["LL"]; ids_n, ln_n, _ = TAB["NULL"]
        lc = torch.full((B, nslots), -1, dtype=I64, device=dev)
        lc = torch.where(ln_p[pre] > 0, ids_p[pre, (ln_p[pre] - 1).clamp(min=0)], lc)
        lastmid_j = torch.where(midmask, mid_pos.expand_as(midmask), -1).max(-1).values
        lm_idx = mids.gather(2, lastmid_j.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        lc = torch.where(lastmid_j >= 0, ids_c[lm_idx, ln_c[lm_idx] - 1], lc)
        lc = torch.where(ln_s[suf] > 0, ids_s[suf, (ln_s[suf] - 1).clamp(min=0)], lc)
        b = g["M"][bidx, xn.clamp(min=0)]; lc = torch.where(empty, ids_c[b, ln_c[b] - 1], lc)
        cs = core_single; lc = torch.where(n == 1, ids_c[cs, ln_c[cs] - 1], lc)
        nl_ = g["null"][:, None].expand(B, nslots); lc = torch.where(isnull, ids_n[nl_, ln_n[nl_] - 1], lc)
        ll_ = g["ll"][:, None].expand(B, nslots); lc = torch.where(dec_l & (ln_ll[ll_] > 0), ids_ll[ll_, (ln_ll[ll_] - 1).clamp(min=0)], lc)
        return lc
    # context switch: iterate (prev word's last char -> prefix table) to a fixed point
    use2 = torch.zeros((B, nslots), dtype=torch.bool, device=dev)
    for it in range(6):
        pre = torch.where(use2, pre2, pre0); h, ln, empty = assemble(pre); lc = lastchar(pre, empty)
        cls = GCLS_LAST[lc.clamp(min=0)]; inset = g["ctx"].gather(1, cls.clamp(max=len(GS.GCLS) - 1)) & (cls < len(GS.GCLS))
        new = torch.zeros_like(use2); new[:, 1:] = inset[:, :-1]
        if torch.equal(new, use2): break
        use2 = new
    pre = torch.where(use2, pre2, pre0); h, ln, empty = assemble(pre)
    h = torch.where(isnull, hn, h); ln = torch.where(isnull, ln_, ln)
    h = torch.where(dec_f, (((lfh * POW_T[ln]) & MASK) + h) & MASK, h); ln = torch.where(dec_f, ln + lfl, ln)
    h = torch.where(dec_l, ((h * POW_T[lll]) & MASK) + llh, h) & MASK; ln = torch.where(dec_l, ln + lll, ln)
    # hash also encodes length (distinct strings with equal polynomial hash are vanishingly rare; length guards prefix-free issues)
    h = (h * 131 + ln) & MASK
    return dict(valid=valid, isnull=isnull, src=src, h=h, len=ln, use2=use2, pre=pre, suf=suf, mids=mids, midmask=midmask, n=n,
                x1=x1, xn=xn, core_single=core_single, empty=empty, dec_f=dec_f, dec_l=dec_l)

def chars(g, e, nslots):
    """character buffer [B, S, W] (-1 pad) for battery statistics."""
    B = e["h"].shape[0]; W = 2 + 2 + (LMAX - 2) * 4 + 5 + 2; buf = torch.full((B, nslots, W), -1, dtype=I64, device=dev); off = torch.zeros((B, nslots), dtype=I64, device=dev)
    ar = torch.arange(W, device=dev)
    def put(ids, ln, cond):
        nonlocal off
        for j in range(ids.shape[-1]):
            m = cond & (j < ln)
            pos = (off + j).clamp(max=W - 1)
            cur = buf.gather(2, pos.unsqueeze(-1)).squeeze(-1)
            buf.scatter_(2, pos.unsqueeze(-1), torch.where(m, ids[..., j], cur).unsqueeze(-1))
        off = off + torch.where(cond, ln, 0)
    bidx = torch.arange(B, device=dev)[:, None]
    def comp(name, idx): ids, ln, _ = TAB[name]; return ids[idx], ln[idx]
    normal = (~e["isnull"]) & (e["n"] >= 2) & (~e["empty"]); single = (~e["isnull"]) & (e["n"] == 1); emp = (~e["isnull"]) & (e["n"] >= 2) & e["empty"]
    put(*comp("LF", g["lf"][:, None].expand_as(e["h"])), e["dec_f"])
    put(*comp("NULL", g["null"][:, None].expand_as(e["h"])), e["isnull"])
    put(*comp("CORE", e["core_single"]), single)
    a = g["M"][bidx, e["x1"].clamp(min=0)]; b = g["M"][bidx, e["xn"].clamp(min=0)]
    put(*comp("CORE", a), emp); put(*comp("CORE", b), emp)
    put(*comp("PRE", e["pre"]), normal)
    for j in range(LMAX): put(*comp("CORE", e["mids"][:, :, j]), normal & e["midmask"][:, :, j])
    put(*comp("SUF", e["suf"]), normal)
    put(*comp("LL", g["ll"][:, None].expand_as(e["h"])), e["dec_l"])
    return buf, off

# ---------------------------------------------------------------- decoding check (key-holder dictionary), batched
def keys(e, lay, nslots):
    f = lay["first"][None, :nslots].long(); l = lay["last"][None, :nslots].long()
    return (e["h"] & ((1 << 47) - 1)) | (f << 47) | (l << 48) | (e["use2"].long() << 49)
def decode_acc(g, dict_streams, test_streams, arr, lay_d, nd, lay_t, nt, seeds=(100, 101, 102), test_seed=7):
    B = g["mode"].shape[0]; cand = torch.arange(B, device=dev)[:, None]
    K, S = [], []
    for s in seeds:
        gen = torch.Generator(device=dev); gen.manual_seed(s); e = encode(g, dict_streams, arr, lay_d, nd, gen)
        k = keys(e, lay_d, nd); m = e["valid"]; K.append(((cand << 50) | k)[m]); S.append(e["src"][m])
    K = torch.cat(K); S = torch.cat(S) + 1                            # src+1 so null = 0
    # majority source per key
    o = torch.argsort(K * 0 + S, stable=True); K, S = K[o], S[o]; o = torch.argsort(K, stable=True); K, S = K[o], S[o]
    pair = torch.stack([K, S], 1); up, cnt = torch.unique_consecutive(pair, dim=0, return_counts=True)
    # for each key pick the source with the largest count
    o = torch.argsort(-cnt, stable=True); up, cnt = up[o], cnt[o]; o = torch.argsort(up[:, 0], stable=True); up = up[o]
    first = torch.ones(len(up), dtype=torch.bool, device=dev); first[1:] = up[1:, 0] != up[:-1, 0]
    dk, ds = up[first, 0], up[first, 1]
    gen = torch.Generator(device=dev); gen.manual_seed(test_seed); e = encode(g, test_streams, arr, lay_t, nt, gen)
    k = (cand << 50) | keys(e, lay_t, nt); pos = torch.searchsorted(dk, k).clamp(max=len(dk) - 1)
    ok = (dk[pos] == k) & (ds[pos] == e["src"] + 1) & e["valid"]
    return ok.sum(1).float() / e["valid"].sum(1).clamp(min=1).float()

# ---------------------------------------------------------------- battery on GPU
class Layout12k:
    """index structures of the fixed layout for the first T slots."""
    def __init__(self, T, seed=0):
        lay = layout(T); self.lay = lay; self.T = T
        line = lay["line"].cpu().numpy(); page = lay["page"].cpu().numpy()
        lines = {}
        for i, l in enumerate(line): lines.setdefault(l, []).append(i)
        self.lines = [lines[k] for k in sorted(lines)]
        pages = {}
        for li, idx in enumerate(self.lines): pages.setdefault(page[idx[0]], []).append(li)
        self.pages = [pages[k] for k in sorted(pages)]
        t = lambda x: torch.tensor(x, dtype=I64, device=dev)
        L3 = [l for l in self.lines if len(l) >= 3]
        self.s5_first = t([l[0] for l in L3]); self.s5_mid = t([i for l in L3 for i in l[1:-1]]); self.s6_last = t([l[-1] for l in L3])
        q0, q4 = [], []
        for l in self.lines:
            mid = l[1:-1]
            if len(mid) < 5: continue
            for i, w in enumerate(mid):
                k = int(5 * i / len(mid))
                if k == 0: q0.append(w)
                elif k >= 4: q4.append(w)
        self.q0, self.q4 = t(q0), t(q4)
        self.pair_a = t([a for l in self.lines for a, b in zip(l, l[1:])]); self.pair_b = t([b for l in self.lines for a, b in zip(l, l[1:])])
        self.line_of_pair = None
        # S12 pairs
        sa, sb, aa, ab = [], [], [], []
        for pg in self.pages:
            for li, nx in zip(pg, pg[1:]):
                l, n_ = self.lines[li], self.lines[nx]
                for i in range(len(l)):
                    for j in range(i + 1, len(l)): sa.append(l[i]); sb.append(l[j])
                for x in l:
                    for y in n_: aa.append(x); ab.append(y)
        self.s12 = (t(sa), t(sb), t(aa), t(ab))
        self.rng = random.Random(seed)
        # S11 near windows: token -> previous 3 lines' tokens (pages with > 3 lines)
        keys_ = [pi for pi, pg in enumerate(self.pages) if len(pg) > 3]; self.s11_keys = keys_
        tok, win = [], []
        for pi in keys_:
            pg = self.pages[pi]
            for j in range(3, len(pg)):
                pn = [w for li in pg[j - 3:j] for w in self.lines[li]]
                for w in self.lines[pg[j]]: tok.append(w); win.append(pn)
        mw = max(len(x) for x in win); self.s11_tok = t(tok); self.s11_near = t([x + [-1] * (mw - len(x)) for x in win])
        self.s11_meta = [(pi, j) for pi in keys_ for j in range(3, len(self.pages[pi])) for _ in self.lines[self.pages[pi][j]]]
    def far_windows(self):
        """one random comparison window per (page, line), as in battery.S11 (fresh draw per call)."""
        keys_ = self.s11_keys; cache = {}; win = []
        for pi, j in self.s11_meta:
            if (pi, j) not in cache:
                others = [o for o in keys_ if o != pi]; o = self.pages[self.rng.choice(others)]; st = self.rng.randrange(0, len(o) - 2)
                cache[(pi, j)] = [w for li in o[st:st + 3] for w in self.lines[li]]
            win.append(cache[(pi, j)])
        mw = max(len(x) for x in win); return torch.tensor([x + [-1] * (mw - len(x)) for x in win], dtype=I64, device=dev)

def _ent(c):
    n = c.sum(-1, keepdim=True).clamp(min=1); p = c / n; return -(torch.where(p > 0, p * torch.log2(p), 0)).sum(-1)
def _jsd(a, b):
    na, nb = a.sum(-1, keepdim=True), b.sum(-1, keepdim=True); p, q = a / na.clamp(min=1), b / nb.clamp(min=1); m = (p + q) / 2
    f = lambda x: torch.where(x > 0, x * torch.log2(x / torch.where(m > 0, m, 1)), 0).sum(-1)
    return 0.5 * f(p) + 0.5 * f(q)
def _mi(x, y, V):
    """x, y: [B, n] ids < V -> MI in bits per row."""
    B = x.shape[0]; idx = (torch.arange(B, device=dev)[:, None] * V * V + x * V + y).reshape(-1)
    c = torch.bincount(idx, minlength=B * V * V).reshape(B, V, V).float(); n = c.sum((1, 2), keepdim=True)
    a = c.sum(2, keepdim=True); b = c.sum(1, keepdim=True)
    return torch.where(c > 0, c / n * torch.log2(c * n / (a * b).clamp(min=1e-30)), 0).sum((1, 2))
def _cnt(x, V):
    B = x.shape[0]; idx = (torch.arange(B, device=dev)[:, None] * V + x).reshape(-1); return torch.bincount(idx, minlength=B * V).reshape(B, V).float()
def battery_gpu(buf, ln, h, L, gen):
    """buf [B, T, W] chars (-1 pad), ln [B, T], h [B, T] word hashes. Same definitions as vms/battery.py."""
    B, T, W = buf.shape; r = {}
    first = buf[:, :, 0]; lastc = buf.gather(2, (ln - 1).clamp(min=0).unsqueeze(-1)).squeeze(-1)
    # S1: stream = words joined by spaces, lines by newlines
    lastslot = torch.zeros(T, dtype=torch.bool, device=dev); lastslot[[l[-1] for l in L.lines]] = True
    sep = torch.where(lastslot, NL, SP)[None, :].expand(B, T).clone(); sep[:, -1] = -1
    uni = _cnt(buf.clamp(min=0).reshape(B, -1), NC) - _cnt(torch.zeros_like(buf.reshape(B, -1)), NC) * 0
    uni = uni - torch.zeros(1, device=dev)
    # unigram: count real chars only
    real = (buf >= 0).reshape(B, -1); idx = (torch.arange(B, device=dev)[:, None] * NC + buf.clamp(min=0).reshape(B, -1))[real]
    uni = torch.bincount(idx, minlength=B * NC).reshape(B, NC).float() + _cnt(sep[:, :-1], NC)
    # bigrams: within word, word->sep, sep->next word
    V2 = NC * NC; bi = torch.zeros(B * V2, device=dev)
    a, b = buf[:, :, :-1], buf[:, :, 1:]; m = (a >= 0) & (b >= 0)
    ii = (torch.arange(B, device=dev)[:, None, None] * V2 + a.clamp(min=0) * NC + b.clamp(min=0))[m]; bi += torch.bincount(ii, minlength=B * V2).float()
    ii = (torch.arange(B, device=dev)[:, None] * V2 + lastc * NC + sep.clamp(min=0))[:, :-1].reshape(-1); bi += torch.bincount(ii, minlength=B * V2).float()
    ii = (torch.arange(B, device=dev)[:, None] * V2 + sep[:, :-1].clamp(min=0) * NC + first[:, 1:]).reshape(-1); bi += torch.bincount(ii, minlength=B * V2).float()
    r["S1_h2"] = _ent(bi.reshape(B, V2)) - _ent(uni)
    # S2/S3: word frequencies
    cand = torch.arange(B, device=dev)[:, None]; key = ((cand << 50) | h).reshape(-1); ks, _ = torch.sort(key); u, cnt = torch.unique_consecutive(ks, return_counts=True)
    cu = u >> 50; o = torch.argsort(cu * (1 << 30) + (1 << 30) - 1 - cnt); cu, cnt = cu[o], cnt[o]
    start = torch.zeros(B, dtype=I64, device=dev); ntypes = torch.bincount(cu, minlength=B); start[1:] = torch.cumsum(ntypes, 0)[:-1]
    rk = (torch.arange(len(cu), device=dev) - start[cu] + 1).float()
    m = (rk >= 5) & (rk <= torch.minimum(torch.full_like(rk, 1000), ntypes[cu].float()))
    x, y = torch.log(rk), torch.log(cnt.float()); w = m.float()
    sw = torch.zeros(B, device=dev).index_add_(0, cu, w); sx = torch.zeros(B, device=dev).index_add_(0, cu, w * x); sy = torch.zeros(B, device=dev).index_add_(0, cu, w * y)
    sxx = torch.zeros(B, device=dev).index_add_(0, cu, w * x * x); sxy = torch.zeros(B, device=dev).index_add_(0, cu, w * x * y)
    slope = (sw * sxy - sx * sy) / (sw * sxx - sx * sx); r["S2_zipf"] = torch.where(sw > 10, slope, torch.nan)
    hap = torch.zeros(B, device=dev).index_add_(0, cu, (cnt == 1).float()); r["S3_hapax"] = hap / ntypes.float()
    r["S4_wlen"] = ln.float().mean(1)
    # S5-S7
    r["S5_line_start"] = _jsd(_cnt(first[:, L.s5_first], NC), _cnt(first[:, L.s5_mid], NC))
    r["S6_line_end"] = _jsd(_cnt(lastc[:, L.s6_last], NC), _cnt(lastc[:, L.s5_mid], NC))
    r["S7_gradient"] = _jsd(_cnt(first[:, L.q0], NC), _cnt(first[:, L.q4], NC))
    # S8/S9 MI excess with 5 token shuffles
    top = torch.zeros(B * T, dtype=I64, device=dev)
    # top-50 word id per token: rank of its hash among its candidate's types (ties broken by order above)
    rank_by_key = torch.full((len(u),), 50, dtype=I64, device=dev)
    rr = (torch.arange(len(cu), device=dev) - start[cu]); keep = rr < 50
    # map sorted-by-count positions back to unique keys
    uo = u[o]; ord_u = torch.argsort(uo); pos = torch.searchsorted(uo[ord_u], key); wid = torch.where(keep[ord_u][pos], rr[ord_u][pos], 50).reshape(B, T)
    def mi_ex(fx, fy, V):
        real = _mi(fx[:, L.pair_a], fy[:, L.pair_b], V); sh = []
        for _ in range(5):
            perm = torch.argsort(torch.rand((B, T), generator=gen, device=dev), 1); px, py = fx.gather(1, perm), fy.gather(1, perm)
            sh.append(_mi(px[:, L.pair_a], py[:, L.pair_b], V))
        return real - torch.stack(sh).mean(0)
    r["S8_cross_space_mi"] = mi_ex(lastc, first, NC)
    r["S9_top50_mi"] = mi_ex(wid, wid, 51)
    r["S10_redup"] = (h[:, L.pair_a] == h[:, L.pair_b]).float().mean(1)
    # S11
    near_w = L.s11_near; far_w = L.far_windows(); tok = L.s11_tok; l3 = ln[:, tok] >= 3; ht = h[:, tok]
    def member(win):
        hw = h[:, win.clamp(min=0)]; return ((hw == ht.unsqueeze(-1)) & (win >= 0)[None]).any(-1)
    near = (member(near_w) & l3).sum(1).float(); far = (member(far_w) & l3).sum(1).float(); tot = l3.sum(1).float()
    r["S11_local_repeat"] = torch.where(tot > 0, (near / tot) / torch.clamp(far / tot, min=1e-9), torch.nan)
    sa, sb, aa, ab = L.s12; ok_s = (ln[:, sa] >= 3) & (ln[:, sb] >= 3); ok_a = (ln[:, aa] >= 3) & (ln[:, ab] >= 3)
    same = ((h[:, sa] == h[:, sb]) & ok_s).sum(1).float(); ns = ok_s.sum(1).float(); adj = ((h[:, aa] == h[:, ab]) & ok_a).sum(1).float(); na = ok_a.sum(1).float()
    r["S12_sameline_ratio"] = torch.where((ns > 0) & (na > 0), (same / ns) / torch.clamp(adj / na, min=1e-9), torch.nan)
    return r

# ---------------------------------------------------------------- helpers for strings from buffers (validation only)
def words_of(buf, ln, b):
    out = []
    for t in range(buf.shape[1]):
        out.append("".join(CH[c] for c in buf[b, t, :ln[b, t]].tolist()))
    return out
def pages_from(words, L):
    return {pi: [[words[i] for i in L.lines[li]] for li in pg] for pi, pg in enumerate(L.pages)}

def validate():
    from vms.battery import battery, NAMES
    rng = random.Random(0); tr, ho = GS.plaintext("latin"); T = GS.T
    PL = Plain(); st = PL.build(tr); arr = PL.arrays(); L = Layout12k(T)
    # (1) deterministic genomes: no homophones, no nulls, decorations p in {0,1} -> GPU text must equal CPU text
    pops = []
    for i in range(12):
        g = GS.rand_genome(rng); g["Pa"] = [-1] * 26; g["Sa"] = [-1] * 26; g["Ma"] = [-1] * 26; g["np"] = 0
        g["lfp"] = rng.choice([0, 3]); g["llp"] = rng.choice([0, 3]); g["mode"] = i % 4; g["perm"] = (i // 4) % 2; pops.append(g)
    G = to_t(pops); gen = torch.Generator(device=dev); gen.manual_seed(0); e = encode(G, st, arr, L.lay, T, gen); buf, ln = chars(G, e, T)
    nbad = 0
    for b, g in enumerate(pops):
        pages, src, n = GS.encode(tr, g, 0, N=T); cw = [w for p in pages for l in p for w in l]; gw = words_of(buf, ln, b)[:len(cw)]
        mism = sum(x != y for x, y in zip(cw, gw)); nbad += mism
        print(f"  deterministic genome {b} (mode {GS.MODES[g['mode']]}, perm {g['perm']}): {mism} of {len(cw)} words differ; CPU n {n}, GPU valid {int(e['valid'][b].sum())}", flush=True)
    # hashes consistent with strings?
    for b in range(3):
        gw = words_of(buf, ln, b); hh = e["h"][b].tolist(); d = {}
        for w, x in zip(gw, hh): d.setdefault(x, set()).add(w)
        assert all(len(v) == 1 for v in d.values()), "hash collision / hash-string mismatch"
    # (2) battery: GPU vs CPU on the same texts (S8, S9, S11 involve random shuffles/draws: compare loosely)
    rs = battery_gpu(buf, ln, e["h"], L, gen); worst = {}
    for b in range(4):
        cb = battery(pages_from(words_of(buf, ln, b), L))
        for n_ in NAMES: worst[n_] = max(worst.get(n_, 0), abs(float(rs[n_][b]) - cb[n_]))
    print("  battery |GPU - CPU| max over 4 texts:", {k: round(v, 4) for k, v in worst.items()}, flush=True)
    # (3) decode accuracy GPU vs CPU (random genomes with homophones: stochastic, compare loosely)
    h = len(tr) // 2; PL2 = Plain(); d_st = PL2.build(tr[:h]); t_st = PL2.build(tr[h:]); arr2 = PL2.arrays()
    nd = int(max(v.numel() for v in d_st.values()) * 1.4) + 10; lay_d = layout(nd)
    pops2 = [GS.rand_genome(rng) for _ in range(6)]; acc = decode_acc(to_t(pops2), d_st, t_st, arr2, lay_d, nd, L.lay, T)
    for i, g in enumerate(pops2): print(f"  decode acc genome {i}: GPU {float(acc[i]):.3f}  CPU {GS.decode_acc(g, tr[:h], tr[h:]):.3f}", flush=True)
    return nbad, worst

if __name__ == "__main__":
    t0 = time.time(); validate(); print(f"validation {time.time() - t0:.0f}s")
