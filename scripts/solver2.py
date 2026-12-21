"""Solver v2 (menu rank 1; design: reports/solver_design.md). Latent, slot-conditioned segmentation with Bayesian EM.
A cipher word (tuple of glyph-unit ids) is cut into chunks of 1..K units. Each chunk has a slot class (I initial, M medial,
F final, W whole word). Noisy channel: theta[chunk, u] = P(chunk | plaintext unit u, slot of chunk), normalised over the chunks
of each slot class (a generative model of the cipher, so summing over segmentations is a proper marginal); u is a letter, a
letter n-gram, or NULL (an inserted null chunk, with a fixed insertion cost LOG_PNULL). The plaintext prior inside the lattice is a letter bigram LM with word-boundary symbols.
E-step: log-likelihood of every word type by a log-space forward pass over (position, last letter), with gradients through
torch autograd (d logL / d log theta = expected counts). M-step: MAP with a sparse Dirichlet (alpha < 1).
All restarts run as one batch. Decoding is Viterbi under the hard key (argmax theta); final scoring uses decipher.py's 5-gram objective.
No Voynich text and no bank ciphertext is read by this file; callers supply the words."""
import math, random, collections
import numpy as np, torch
SLOTS = ("I", "M", "F", "W")
LOG_PNULL = math.log(0.05)
class Bigram:
    def __init__(self, words, alpha=None):
        self.alpha = alpha or sorted({c for w in words for c in w}); self.ix = {c: i for i, c in enumerate(self.alpha)}
        V = len(self.alpha); self.BOS = V; self.EOS = V; self.V = V + 1             # state V = word boundary
        C = np.full((V + 1, V + 1), 0.1)
        for w in words:
            s = [self.BOS] + [self.ix[c] for c in w if c in self.ix] + [self.EOS]
            for a, b in zip(s, s[1:]): C[a, b] += 1
        C[:, self.BOS] = np.where(np.arange(V + 1) == self.BOS, 1e-9, C[:, self.BOS])  # EOS column shared with BOS id; boundary->boundary impossible
        self.logp = np.log(C / C.sum(1, keepdims=True))
def chunk_inventory(words, K=3, min_count=3):
    """chunk types per slot class: substrings of length 1..K seen >= min_count times in that slot (W: whole words of length <= K)"""
    cnt = collections.Counter()
    for w in words:
        n = len(w)
        if n <= K: cnt[("W", w)] += 1
        for i in range(n):
            for j in range(i + 1, min(n, i + K) + 1):
                if i == 0 and j == n: continue
                s = "I" if i == 0 else "F" if j == n else "M"; cnt[(s, w[i:j])] += 1
    keep = [k for k, c in cnt.items() if c >= min_count]
    return {k: i for i, k in enumerate(sorted(keep, key=lambda k: -cnt[k]))}
class Lattice:
    """for every word type: the list of spans (i, j, chunk id); spans whose chunk is not in the inventory are absent"""
    def __init__(self, words, inv, K=3, maxlen=14):
        cw = collections.Counter(w for w in words if 0 < len(w) <= maxlen); self.types = list(cw); self.cnt = np.array([cw[w] for w in self.types], float)
        self.K, self.L = K, max(len(w) for w in self.types); T = len(self.types)
        # span table: CH[t, i, d] = chunk id of w[i:i+d+1] (or -1), over i < L, d < K
        CH = np.full((T, self.L, K), -1, np.int64); self.n = np.array([len(w) for w in self.types])
        for t, w in enumerate(self.types):
            n = len(w)
            for i in range(n):
                for d in range(min(K, n - i)):
                    j = i + d + 1; s = "W" if (i == 0 and j == n) else "I" if i == 0 else "F" if j == n else "M"
                    CH[t, i, d] = inv.get((s, w[i:j]), -1)
        self.CH = CH
class Units:
    """plaintext units: single letters, top letter n-grams, and NULL (index U-1). E[u, a] = log P_bigram(seq(u) | prev a); last[u, a]"""
    def __init__(self, lm, words, n_bi=40, n_tri=20):
        V = len(lm.alpha); g2 = collections.Counter(); g3 = collections.Counter()
        for w in words:
            for i in range(len(w) - 1): g2[w[i:i + 2]] += 1
            for i in range(len(w) - 2): g3[w[i:i + 3]] += 1
        seqs = [(c,) for c in lm.alpha] + [tuple(k) for k, _ in g2.most_common(n_bi)] + [tuple(k) for k, _ in g3.most_common(n_tri)]
        self.seqs = seqs + [()]; self.U = len(self.seqs); self.NULL = self.U - 1
        E = np.zeros((self.U, lm.V)); last = np.zeros((self.U, lm.V), np.int64)
        for u, s in enumerate(self.seqs):
            for a in range(lm.V):
                lp, prev = 0.0, a
                for c in s: x = lm.ix[c]; lp += lm.logp[prev, x]; prev = x
                E[u, a] = lp; last[u, a] = prev
        self.E, self.last = E, last
def forward(logtheta, lat, units, lm, dev):
    """logtheta: (R, C, U) log P(u | chunk). Returns ((R,) total log-likelihood of training tokens, (R, T) per type).
    Structure used: a non-null unit u always ends in letter last(u) whatever the previous letter; NULL keeps the state."""
    R = logtheta.shape[0]; T, L, K = lat.CH.shape; V = lm.V; U = units.U; NU = units.NULL
    CH = torch.tensor(lat.CH, device=dev); valid = CH >= 0; CHc = CH.clamp_min(0)
    E = torch.tensor(units.E[:NU], device=dev, dtype=torch.float32)                # (U-1, V) over prev a
    lastu = torch.tensor(units.last[:NU, 0], device=dev)                           # (U-1,)
    onehot = torch.zeros(NU, V, device=dev); onehot[torch.arange(NU, device=dev), lastu] = 1.0
    n = torch.tensor(lat.n, device=dev); NEG = -1e30
    alpha = [torch.full((R, T, V), NEG, device=dev)]; alpha[0][:, :, lm.BOS] = 0.0
    for j in range(1, L + 1):
        terms = []
        for d in range(K):
            i = j - d - 1
            if i < 0: break
            ch = CHc[:, i, d]; ok = valid[:, i, d]; lt = logtheta[:, ch, :]          # (R, T, U)
            a = alpha[i]                                                           # (R, T, V)
            A = torch.logsumexp(a[..., :, None] + E.T[None, None], 2) + lt[..., :NU]   # (R, T, U-1): via unit u, any prev
            m = A.max(-1, keepdim=True).values.clamp_min(-1e29)
            nn = torch.log((torch.exp(A - m) @ onehot).clamp_min(1e-38)) + m       # (R, T, V): grouped by last letter
            nul = a + lt[..., NU:NU + 1] + LOG_PNULL                               # NULL: state unchanged, insertion cost
            sc = torch.logaddexp(nn, nul)
            terms.append(torch.where(ok[None, :, None], sc, torch.full_like(sc, NEG)))
        alpha.append(torch.logsumexp(torch.stack(terms, 0), 0))
    AL = torch.stack(alpha, 2)                                                      # (R, T, L+1, V)
    fin = AL[:, torch.arange(T, device=dev), n, :] + torch.tensor(lm.logp[:, lm.EOS], device=dev, dtype=torch.float32)[None, None]
    ll = torch.logsumexp(fin, -1)
    return (ll.clamp_min(-1e4) * torch.tensor(lat.cnt, device=dev, dtype=torch.float32)[None]).sum(1), ll
def slot_norm(th, slot_of):
    """normalise theta (R, C, U) over the chunks of each slot class, separately for every unit u"""
    out = th.clone()
    for sidx in slot_of.unique():
        m = slot_of == sidx; out[:, m, :] = th[:, m, :] / th[:, m, :].sum(1, keepdim=True).clamp_min(1e-30)
    return out
def em(lat, units, lm, inv, restarts=8, iters=40, alpha_prior=0.1, seed=0, dev="cpu", log=None):
    torch.manual_seed(seed); U = units.U; C = len(inv)
    slot_of = torch.zeros(C, dtype=torch.long, device=dev)
    for (sl, _), c in inv.items(): slot_of[c] = SLOTS.index(sl)
    th = slot_norm(torch.distributions.Dirichlet(torch.full((C,), 0.5)).sample((restarts, U)).permute(0, 2, 1).to(dev), slot_of)
    best = None
    for it in range(iters):
        lt = torch.log(th.clamp_min(1e-12)).requires_grad_(True)
        tot, _ = forward(lt, lat, units, lm, dev); tot.sum().backward()
        cnt = lt.grad.detach()                                                       # expected counts per (r, chunk, u)
        th = slot_norm((cnt + alpha_prior - 1).clamp_min(1e-6), slot_of)
        if log and (it % 10 == 0 or it == iters - 1): log(f"  EM it {it:3d} logL/token best {float(tot.detach().max()) / lat.cnt.sum():.3f}")
        best = tot.detach()
    return th, best
def hard_key(th_r, units, prior):
    """chunk -> unit by argmax_u P(chunk | u) * P(u); prior: (U,) unit probabilities (letter unigram frequencies; NULL = 0.05)"""
    return (torch.log(th_r.clamp_min(1e-30)) + torch.log(torch.as_tensor(prior, dtype=th_r.dtype, device=th_r.device).clamp_min(1e-30))).argmax(-1).cpu().numpy()
def unit_prior(units, words):
    c = collections.Counter(ch for w in words for ch in w); tot = sum(c.values()); p = np.zeros(units.U)
    for u, sq in enumerate(units.seqs[:-1]): p[u] = c[sq[0]] / tot if len(sq) == 1 else 0.02 / units.U
    p[units.NULL] = 0.05; return p / p.sum()
LOG_SKIP = math.log(0.01)
def viterbi_decode(words, key, inv, units, lm, K=3, segments=False, skip=False):
    """skip=True adds an edge that consumes one glyph and emits nothing (cost LOG_SKIP): one corrupted glyph no longer kills a word"""
    """hard key: chunk id -> unit; best segmentation per word under the bigram LM; unknown chunks are not allowed (word -> '')"""
    out = []
    for w in words:
        n = len(w); best = {(0, lm.BOS): (0.0, "", ())}
        for i in range(n):
            for (pi, a), (sc, txt, seg) in [kv for kv in best.items() if kv[0][0] == i]:
                for d in range(min(K, n - i)):
                    j = i + d + 1; s = "W" if (i == 0 and j == n) else "I" if i == 0 else "F" if j == n else "M"; c = inv.get((s, w[i:j]))
                    if c is None: continue
                    u = int(key[c]); b = int(units.last[u, a]); ns = sc + units.E[u, a] + (LOG_PNULL if u == units.NULL else 0.0); nt = txt + "".join(units.seqs[u])   # NULL costs the same as in forward()
                    if (j, b) not in best or best[(j, b)][0] < ns: best[(j, b)] = (ns, nt, seg + (c,))
                if skip is True and ((i + 1, a) not in best or best[(i + 1, a)][0] < sc + LOG_SKIP): best[(i + 1, a)] = (sc + LOG_SKIP, txt, seg)
        ends = [(sc + lm.logp[a, lm.EOS], txt, seg) for (j, a), (sc, txt, seg) in best.items() if j == n]
        if not ends and skip == "fallback":   # no strict parse: retry this word with skip edges
            out.append(viterbi_decode([w], key, inv, units, lm, K=K, segments=segments, skip=True)[0]); continue
        e = max(ends, key=lambda x: x[0]) if ends else (0, "", ())
        out.append(e[2] if segments else e[1])
    return out
def pipeline(train_words, test_words, D, lm5, lmb, units, prior, K=3, min_count=None, restarts=16, iters=60, alpha_prior=0.3,
             sa_restarts=64, sa_steps=3000, dev="cpu", log=None, seed=0, merge_slots=True, keep_frac=0.002, em_init=False, composite_filter=False, em_batch=16):
    """EM (bigram prior) for the segmentation, then decipher.py's 5-gram annealer on the induced chunk units.
    Returns decoded test words, the per-token annealer objective, and the chosen EM restart."""
    if min_count is None: min_count = max(3, int(0.002 * len(train_words)))   # chunk support scales with text size (noise chunks are rare)
    inv = chunk_inventory(train_words, K=K, min_count=min_count); lat = Lattice(train_words, inv, K=K)
    # EM restarts in batches of em_batch (memory: 16 restarts x K=3 x 60 n-gram units exceeded 23 GB on the transposition decoy).
    # Batch b uses seed + b, so em_batch=16 reproduces the earlier single call exactly.
    ths, lls = [], []
    for b0 in range(0, restarts, em_batch):
        t_, l_ = em(lat, units, lmb, inv, restarts=min(em_batch, restarts - b0), iters=iters, alpha_prior=alpha_prior, seed=seed + b0 // em_batch, dev=dev, log=log)
        ths.append(t_.detach().cpu() if hasattr(t_, "detach") else t_); lls.append(l_.detach().cpu() if hasattr(l_, "detach") else l_)
        if dev == "cuda": torch.cuda.empty_cache()
    th, ll = torch.cat(ths), torch.cat(lls)
    r = int(torch.argmax(ll)); key = hard_key(th[r], units, prior)
    seg_tr = [s for s in viterbi_decode(train_words, key, inv, units, lmb, K=K, segments=True) if s]
    # noise filter: keep chunk strings carrying >= keep_frac of the segmented chunk tokens; noise creates many rare chunks
    # (stage-4 plant: 47 chunk strings without noise, 159 with 7% noise). Re-segment with the kept chunks only, plus skip edges.
    rev0 = {c: k[1] for k, c in inv.items()}; fc = collections.Counter(rev0[c] for s in seg_tr for c in s); tot = sum(fc.values())
    kept = {x for x, n in fc.items() if n >= keep_frac * tot}
    if composite_filter and K >= 3:
        # drop every kept chunk of length >= 3 that splits into two kept chunks (reading-free). v1 also required EM to read it
        # as NULL or as the concatenation, but EM's hard readings are too inconsistent across slots for that test (dropped
        # nothing on stage4_k3_bi). Cost: a true 3-glyph group whose two parts are both kept groups is lost (measured on
        # the verbose3 plant).
        drop = set()
        for x in kept:
            if len(x) < 3: continue
            if any(x[:i] in kept and x[i:] in kept for i in range(1, len(x))): drop.add(x)
        kept -= drop
    inv = {k: c for k, c in inv.items() if k[1] in kept}
    # skip edges only where a word has no strict parse: always-on skips cost ~10 points of exact segmentation on the clean
    # verbose plant (99.65% -> 90.15%: dropping a 2-glyph group is cheaper than decoding a rare letter in context)
    seg_tr = [s for s in viterbi_decode(train_words, key, inv, units, lmb, K=K, segments=True, skip="fallback") if s]
    seg_te = viterbi_decode(test_words, key, inv, units, lmb, K=K, segments=True, skip="fallback")
    if merge_slots:   # annealer units = chunk strings, the same glyph group in any slot is one unit (verbose/homophonic families)
        rev = {c: k[1] for k, c in inv.items()}
        seg_tr = [tuple(rev[c] for c in s) for s in seg_tr]; seg_te = [tuple(rev[c] for c in s) for s in seg_te]
    prob = D.Problem(seg_tr, []); ik = None
    if em_init:   # start a quarter of the annealer restarts from the EM key (a chunk mapped to a letter bigram gives both letters)
        ik = np.full(2 * prob.U, lm5.BOS, dtype=np.int64); vote = collections.defaultdict(collections.Counter)
        for (sl, x), c in inv.items():
            u = prob.uid.get(x if merge_slots else c)
            if u is not None: vote[u][int(key[c])] += 1
        for u, v in vote.items():
            seq = [ch for ch in units.seqs[v.most_common(1)[0][0]] if ch in lm5.ix][:2]
            for j, ch in enumerate(seq): ik[u + j * prob.U] = lm5.ix[ch]
    k5, obj = D.anneal(prob, lm5, restarts=sa_restarts, steps=sa_steps, log=log, init_key=ik)
    # held-out objective (the claim statistic candidate): the annealed key applied to the held-out units, scored by decipher.score;
    # held-out units never seen in training decode to NULL
    pt = D.Problem([s for s in seg_te if s], []); kt = torch.full((1, 2 * pt.U), lm5.BOS, device=D.dev, dtype=torch.long)
    for j, u in enumerate(pt.units):
        i = prob.uid.get(u)
        if i is not None: kt[0, j] = int(k5[i]); kt[0, pt.U + j] = int(k5[prob.U + i])
    obj_ho = float(D.score(kt, pt, lm5)[0]) / pt.ntok
    dec = []
    for s in seg_te:
        o = []
        for u in s:
            i = prob.uid.get(u)
            if i is None: continue
            for c in (k5[i], k5[prob.U + i]):
                if c < lm5.V - 2: o.append(lm5.alpha[c])
        dec.append("".join(o))
    return dec, obj, dict(obj_heldout=obj_ho, kept=sorted(kept), null_chunks=sum(int(key[c]) == units.NULL for c in inv.values()), kept_chunks=len(kept), merge_slots=merge_slots, em_restart=r, em_ll=float(ll[r]) / lat.cnt.sum(), chunks=len(inv), units5=prob.U)
