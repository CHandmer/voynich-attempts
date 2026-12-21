"""GA scheme search v3 (registered in NOTES before any run): same slot-cipher family, fitness, constraint and held-out score as v2,
with a representation and population structure designed against founder drift and diversity collapse (Casey, 2026-11-22).

Changes from v2 (ga_gpu_run.py):
- Representation: the core table is a permutation of the 41 cores. The first 26 entries are each letter's primary core; the other 15 form
  a pool, and each pool core can be owned by one letter as its homophone. The core spelling is therefore one-to-one by construction, so
  mutation and crossover cannot break it.
- Operators: mutation swaps two letters' entries or reassigns one; transpositions on the core permutation. Crossover is per letter on
  the many-to-one prefix and suffix tables (positions mean the same in both parents) and whole-block on the core permutation.
- Islands: 4 islands, one per chunk mode. Every 10 generations each island sends its best 4 to the next island.
- Immigration: each generation 10% of each island is new material (half fresh founders, half fresh x island elite).
  An island restarts (keeping its best 4) if its diversity falls below 0.15.
- Founders: one third frequency-ranked with noise (v2's start), two thirds uniform random.
- Stopping: min 150 and max 600 generations; stop once the best has not improved by >= 0.1 for 60 generations.
- v3.1 (amendment after the English probe, see NOTES): founders and immigrants come from a per-mode pool of decodable genomes
  (GA on decode accuracy alone, threshold 0.965), so new material is viable.
- v3.6 (deviation, final): no adaptation on islands without a feasible member; final pick re-scored on 5 seeds; GPU duty cycle;
  free711 = constraint off, fitness = S7 + S11 only.
- v3.5 (amendment): per-island adaptive mutation scale, x0.9 when < half the island is feasible, else x1.05 (0.1-2).
- v3.4 (amendment): train-side decode threshold 0.96; planted control falls back to the next mode if a pool is empty.
- v3.2 (amendment): invertibility measured against the lexicon (Ctx3), not a dictionary from half of train.
- Logs, every generation: feasible fraction, per-island diversity and per-island best.

usage: ga_gpu_v3.py <corpus key|latin|english> <plain|gibberish|shuffled|planted|plantedfar|free> [seed] [pop]  -> data/ga_v3/<tag>.json
  planted    = a random decodable scheme from a lexicon-checked pool, chunk mode = seed % 4 (v3.3)
  plantedfar = the best scheme v2 evolved for this corpus (far from the founders)
  free711    = like free, but only S7 and S11 in the fitness
  free       = plain, with the invertibility constraint switched off (an upper bound on what the family can do)"""
import sys, json, random, time, pathlib, os
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import ga_gpu_run as RUN                     # sets the GPU memory cap (GA_MEMFRAC)
import ga_scheme as GS, ga_gpu as GG
from vms.battery import NAMES
dev = GG.dev; I64 = torch.int64
NP, NS, NC, NPOOL = len(GS.PRE), len(GS.SUF), len(GS.CORE), len(GS.CORE) - 26
SCAL = {k: n for k, n in GS.SIZES.items() if k != "mode"}
NISL = 4; ELITE = 4; MIG = 4; MIG_EVERY = 10; IMM = 0.10; DIV_MIN = 0.15
MIN_G, MAX_G, PATIENCE, EPS = 150, 600, 60, 0.1
DUTY = float(os.environ.get("GA_DUTY", "0.6"))   # sleep DUTY x (generation time) after each generation
POOL_DUTY = float(os.environ.get("GA_POOL_DUTY", "1.3"))   # decode-only pool phase measured 94% SM undamped

def founders(B, mode, rank, gen):
    """B new genotypes for one island: 1/3 frequency-ranked with noise, 2/3 uniform."""
    r = lambda n, shape: torch.randint(0, n, shape, generator=gen, device=dev)
    g = {k: r(n, (B,)) for k, n in SCAL.items()}; g["mode"] = torch.full((B,), mode, dtype=I64, device=dev)
    g["ctx"] = torch.rand((B, len(GS.GCLS)), generator=gen, device=dev) < 0.3
    fr = torch.rand(B, generator=gen, device=dev) < 1 / 3
    pos = torch.empty(26, dtype=torch.float32, device=dev); pos[torch.tensor(rank, device=dev)] = torch.arange(26, dtype=torch.float32, device=dev)
    for k, n in (("P", NP), ("P2", NP), ("S", NS)):
        ranked = (pos * n / 26 + torch.randn((B, 26), generator=gen, device=dev) * 2).long().clamp(0, n - 1)
        g[k] = torch.where(fr[:, None], ranked, r(n, (B, 26)))
    for k, n in (("Pa", NP), ("Sa", NS)):
        g[k] = torch.where(torch.rand((B, 26), generator=gen, device=dev) < 0.2, r(n, (B, 26)), -1)
    # core permutation: frequency-ranked founders give frequent letters low core indices (with noise), as v2 did
    # each of the 41 slots (26 letters, 15 pool) gets a key; slot s receives core rank(key_s), so cp is a permutation
    lk = torch.cat([pos.expand(B, 26) * NC / 26 + torch.randn((B, 26), generator=gen, device=dev) * 3,
                    torch.rand((B, NPOOL), generator=gen, device=dev) * NC], 1)
    key = torch.where(fr[:, None], lk, torch.rand((B, NC), generator=gen, device=dev))
    g["cp"] = torch.argsort(torch.argsort(key, 1), 1)
    g["own"] = torch.where(torch.rand((B, NPOOL), generator=gen, device=dev) < 0.3, r(26, (B, NPOOL)), -1)
    return g

def pheno(g):
    """Genotype -> the v2 phenotype dict the GPU encoder consumes."""
    B = g["cp"].shape[0]; h = {k: g[k] for k in GG.KEYS_S + ["ctx", "P", "P2", "S", "Pa", "Sa"]}
    h["M"] = g["cp"][:, :26].contiguous()
    Ma = torch.full((B, 27), -1, dtype=I64, device=dev)           # column 26 swallows unowned pool slots
    o = torch.where(g["own"] >= 0, g["own"], 26); Ma.scatter_(1, o, g["cp"][:, 26:]); h["Ma"] = Ma[:, :26].contiguous()
    return h

def swap_rows(t, m, gen, lo, hi):
    """Where m, swap two random positions in [lo, hi) of each row."""
    B = t.shape[0]; i = torch.randint(lo, hi, (B,), generator=gen, device=dev); j = torch.randint(lo, hi, (B,), generator=gen, device=dev)
    ar = torch.arange(B, device=dev); ti, tj = t[ar, i].clone(), t[ar, j].clone(); t = t.clone()
    t[ar, i] = torch.where(m, tj, ti); t[ar, j] = torch.where(m, ti, tj); return t

def set_one(t, m, newval, gen):
    B = t.shape[0]; i = torch.randint(0, t.shape[1], (B,), generator=gen, device=dev); ar = torch.arange(B, device=dev); t = t.clone()
    t[ar, i] = torch.where(m, newval, t[ar, i]); return t

# v3.3 (amendment): mutation strength halved after the English probe (feasible fraction 0.33)
def mutate(g, gen, sc=1.0):
    """sc: v3.5 per-island adaptive mutation scale (multiplies every mutation probability)."""
    B = g["cp"].shape[0]; u = lambda p: torch.rand(B, generator=gen, device=dev) < p * sc; h = dict(g)
    for k, n in SCAL.items(): h[k] = torch.where(u(0.02), torch.randint(0, n, (B,), generator=gen, device=dev), g[k])
    h["ctx"] = g["ctx"] ^ (torch.rand(g["ctx"].shape, generator=gen, device=dev) < 0.01 * sc)
    for k, n in (("P", NP), ("P2", NP), ("S", NS)):
        h[k] = swap_rows(g[k], u(0.15), gen, 0, 26); h[k] = set_one(h[k], u(0.15), torch.randint(0, n, (B,), generator=gen, device=dev), gen)
    for k, n in (("Pa", NP), ("Sa", NS)):
        v = torch.where(u(0.5), torch.randint(0, n, (B,), generator=gen, device=dev), -1); h[k] = set_one(g[k], u(0.15), v, gen)
    h["cp"] = swap_rows(g["cp"], u(0.25), gen, 0, NC); h["cp"] = swap_rows(h["cp"], u(0.1), gen, 0, 26)
    h["own"] = set_one(g["own"], u(0.15), torch.randint(-1, 26, (B,), generator=gen, device=dev), gen)
    return h

def cross(a, b, gen):
    B = a["cp"].shape[0]; out = {}
    for k in SCAL: out[k] = torch.where(torch.rand(B, generator=gen, device=dev) < 0.5, a[k], b[k])
    out["mode"] = a["mode"]
    blk = torch.rand(B, generator=gen, device=dev) < 0.5                                  # core permutation + homophone owners as one block
    out["cp"] = torch.where(blk[:, None], a["cp"], b["cp"]); out["own"] = torch.where(blk[:, None], a["own"], b["own"])
    out["ctx"] = torch.where(torch.rand(B, generator=gen, device=dev)[:, None] < 0.5, a["ctx"], b["ctx"])
    for k in ("P", "P2", "S", "Pa", "Sa"):                                              # per letter: same meaning in both parents
        out[k] = torch.where(torch.rand(a[k].shape, generator=gen, device=dev) < 0.5, a[k], b[k])
    return out

class Ctx3(RUN.Ctx):
    """v3.2 (amendment): invertibility is measured against the lexicon, as a key-holder who knows the language and the rules would read.
    v2's dictionary was built from the first half of train only, so a held-out word never seen there counted as a decoding error. That capped
    whole-word encoding at 0.55-0.90 and made the 0.95 rule exclude it in every corpus (NOTES). Now: within-train check = dictionary from all
    of train, test on its second half; held-out check = dictionary from train + held-out, test on held-out. Collisions still cost accuracy."""
    def __init__(self, tr, ho, ref, tol):
        super().__init__(tr, ho, ref, tol)
        self.st_d = self.st_tr; self.nd = self.nd2; self.lay_d = self.lay_d2
        self.st_all = self.P.build(tr + ho); self.nd3 = int(max(v.numel() for v in self.st_all.values()) * 1.4) + 10; self.lay_d3 = GG.layout(self.nd3)
    THR = 0.96                                                                          # v3.4: train-side margin over the 0.95 held-out rule
    def fitness(self, G, seed, bs=32):
        F, K, A = [], [], []
        for i in range(0, G["mode"].shape[0], bs):
            g = {k: v[i:i + bs] for k, v in G.items()}
            S, full = self.stats(g, self.st_tr, seed); d = torch.nan_to_num((S - self.ref).abs() / self.tol, nan=5.0).clamp(max=5); f = d.sum(1); k = (d <= 1).sum(1)
            acc = GG.decode_acc(g, self.st_d, self.st_t, self.arr, self.lay_d, self.nd, self.L.lay, self.T)
            f = torch.where(acc < self.THR, 60 + (self.THR - acc) * 100, f); f = torch.where(full, f, torch.full_like(f, 99.0)); k = torch.where(acc < self.THR, 0, k)
            F.append(f); K.append(k); A.append(acc)
        return torch.cat(F), torch.cat(K), torch.cat(A)
def held_out3(ctx, g, ref, tol):
    G = GG.to_t([g]); acc = float(GG.decode_acc(G, ctx.st_all, ctx.st_ho, ctx.arr, ctx.lay_d3, ctx.nd3, ctx.L.lay, ctx.T)[0]); sc, runs = [], []
    for s in range(5):
        S, _ = ctx.stats(G, ctx.st_ho, 500 + s); d = (S[0] - ctx.ref).abs() / ctx.tol; sc.append(int((d <= 1).sum())); runs.append(S[0].tolist())
    return acc, sc, float(np.median(sc)), np.mean(runs, 0).tolist()

def take(g, idx): return {k: v[idx] for k, v in g.items()}
def cat(*gs): return {k: torch.cat([g[k] for g in gs]) for k in gs[0]}

def diversity(g, gen, n=64):
    """Mean normalised Hamming distance between random pairs, over every phenotype gene."""
    h = pheno(g); B = g["cp"].shape[0]; i = torch.randint(0, B, (n,), generator=gen, device=dev); j = torch.randint(0, B, (n,), generator=gen, device=dev)
    parts = [(h[k][i] != h[k][j]).float().reshape(n, -1) for k in ["P", "P2", "S", "M", "Pa", "Sa", "Ma", "ctx"] + list(SCAL)]
    return float(torch.cat(parts, 1).mean())

W711 = None
def fit_pheno_free(ctx, P, seed, free):
    """Fitness without the invertibility gate. free == '711' (v3.6): only S7 (line gradient) and S11 (local repeat) count, to test
    whether the family can reach them at all."""
    global W711
    if W711 is None: W711 = torch.tensor([1.0 if n in ("S7_gradient", "S11_local_repeat") else 0.0 for n in NAMES], device=dev)
    F, K, A = [], [], []
    for i in range(0, P["mode"].shape[0], 32):
        p = {k: v[i:i + 32] for k, v in P.items()}; S, full = ctx.stats(p, ctx.st_tr, seed)
        d = torch.nan_to_num((S - ctx.ref).abs() / ctx.tol, nan=5.0).clamp(max=5); w = W711 if free == "711" else torch.ones_like(W711)
        f = torch.where(full, (d * w).sum(1), torch.full_like(d[:, 0], 99.0))
        F.append(f); K.append((d <= 1).sum(1)); A.append(GG.decode_acc(p, ctx.st_d, ctx.st_t, ctx.arr, ctx.lay_d, ctx.nd, ctx.L.lay, ctx.T))
    return torch.cat(F), torch.cat(K), torch.cat(A)
def fitness(ctx, g, seed, free):
    if not free: return ctx.fitness(pheno(g), seed, bs=32)
    return fit_pheno_free(ctx, pheno(g), seed, free)

POOL_THR, POOL_N, POOL_G = 0.965, 192, 200
def dec_acc(ctx, g):
    A = []
    for i in range(0, g["cp"].shape[0], 32):
        p = pheno({k: v[i:i + 32] for k, v in g.items()}); A.append(GG.decode_acc(p, ctx.st_d, ctx.st_t, ctx.arr, ctx.lay_d, ctx.nd, ctx.L.lay, ctx.T))
    return torch.cat(A)
def build_pool(ctx, mode, rank, gen, log, P=768):
    """v3.1 (amendment): a pool of decodable genomes for one chunk mode, from a GA on decode accuracy alone (with 10% fresh founders
    per generation). Every distinct genome reaching POOL_THR on the within-train split is kept, up to POOL_N."""
    g = founders(P, mode, rank, gen); pool = []; seen = set(); tg = time.time()
    for t in range(POOL_G):
        if POOL_DUTY > 0: torch.cuda.synchronize(); time.sleep(POOL_DUTY * (time.time() - tg))   # v3.6 duty cycle (timing only)
        tg = time.time(); a = dec_acc(ctx, g); o = torch.argsort(-a)
        for i in o[: (a >= POOL_THR).sum()].tolist():
            h = hash(tuple(torch.cat([pheno(take(g, torch.tensor([i], device=dev)))[k].reshape(-1) for k in ["P", "P2", "S", "M", "Pa", "Sa", "Ma"]]).tolist()))
            if h not in seen: seen.add(h); pool.append(take(g, torch.tensor([i], device=dev)))
            if len(pool) >= POOL_N: break
        if len(pool) >= POOL_N: break
        el = take(g, o[:8]); nf = P // 10; nk = P - 8 - nf
        c = torch.randint(0, P, (2, nk, 3), generator=gen, device=dev); w = -a[c]
        pa = c[0].gather(1, w[0].argmin(1, keepdim=True)).squeeze(1); pb = c[1].gather(1, w[1].argmin(1, keepdim=True)).squeeze(1)
        g = cat(el, mutate(cross(take(g, pa), take(g, pb), gen), gen), founders(nf, mode, rank, gen))
    log(f"pool mode {GS.MODES[mode]}: {len(pool)} genomes at decode >= {POOL_THR} after {t + 1} gens (best {float(a.max()):.3f})")
    return cat(*pool) if pool else None
def from_pool(pool, n, mode, rank, gen):
    """n genomes drawn from the pool, each mutated once; fresh founders if the pool is empty."""
    if pool is None: return founders(n, mode, rank, gen)
    return mutate(take(pool, torch.randint(0, pool["cp"].shape[0], (n,), generator=gen, device=dev)), gen)

def run(ctx, POP, seed, rank, log, free=False):
    gen = torch.Generator(device=dev); gen.manual_seed(seed); PI = POP // NISL; NIMM = int(IMM * PI)
    pools = [None] * NISL if free else [build_pool(ctx, m, rank, gen, log) for m in range(NISL)]
    isl = [cat(take(pools[m], torch.arange(min(PI // 2, pools[m]["cp"].shape[0]), device=dev)), from_pool(pools[m], PI - min(PI // 2, pools[m]["cp"].shape[0]), m, rank, gen))
           if pools[m] is not None else founders(PI, m, rank, gen) for m in range(NISL)]
    best = None; hist = []; last_imp = 0; restarts = [0] * NISL; scale = [1.0] * NISL; tg = time.time()
    for t in range(MAX_G):
        G = cat(*isl); f, k, a = fitness(ctx, G, seed * 100000 + t, free); feas = float((f < 60).float().mean())
        bi = int(torch.argmin(f))
        if best is None or float(f[bi]) < best[0] - EPS: last_imp = t
        if best is None or float(f[bi]) < best[0]: best = (float(f[bi]), int(k[bi]), float(a[bi]), GG.from_t(pheno(take(G, torch.tensor([bi], device=dev))), 0))
        fs = f.split(PI); divs = [diversity(x, gen) for x in isl]
        hist.append(dict(gen=t, best=float(f[bi]), k=int(k[bi]), acc=float(a[bi]), median=float(f.median()), feasible=feas,
                         div=divs, island_best=[float(x.min()) for x in fs], scale=list(scale), island_feasible=[float((x < 60).float().mean()) for x in fs]))
        for m in range(NISL):                                                           # v3.5: adapt toward half the island feasible
            fm = float((fs[m] < 60).float().mean())                                     # v3.6: an island with no feasible member is not adapted
            scale[m] = 1.0 if fm == 0 else min(2.0, max(0.1, scale[m] * (0.9 if fm < 0.5 else 1.05)))
        if DUTY > 0: torch.cuda.synchronize(); time.sleep(DUTY * (time.time() - tg))   # v3.6: GPU duty cycle (Casey: <= 50% of the GPU)
        tg = time.time()
        if t % 20 == 0: log(f"gen {t:4d} best {float(f[bi]):.2f} ({int(k[bi])}/12, decode {float(a[bi]):.3f}) median {float(f.median()):.2f} "
                            f"feasible {feas:.2f} div {' '.join(f'{d:.2f}' for d in divs)} island-best {' '.join(f'{float(x.min()):.1f}' for x in fs)} scale {' '.join(f'{x:.2f}' for x in scale)}")
        if t >= MIN_G and t - last_imp >= PATIENCE: break
        new = []
        for m in range(NISL):
            g, fi = isl[m], fs[m]; o = torch.argsort(fi); el = take(g, o[:ELITE])
            if divs[m] < DIV_MIN:                                                       # restart a collapsed island
                restarts[m] += 1; new.append(cat(el, from_pool(pools[m], PI - ELITE, m, rank, gen))); continue
            nk = PI - ELITE - NIMM
            c = torch.randint(0, PI, (2, nk, 3), generator=gen, device=dev); w = fi[c]
            pa = c[0].gather(1, w[0].argmin(1, keepdim=True)).squeeze(1); pb = c[1].gather(1, w[1].argmin(1, keepdim=True)).squeeze(1)
            kids = mutate(cross(take(g, pa), take(g, pb), gen), gen, scale[m])
            fresh = from_pool(pools[m], NIMM, m, rank, gen); half = NIMM // 2
            ep = take(g, o[torch.randint(0, ELITE, (NIMM - half,), generator=gen, device=dev)])
            mixed = cross(ep, take(fresh, torch.arange(half, NIMM, device=dev)), gen)
            new.append(cat(el, kids, take(fresh, torch.arange(half, device=dev)), mixed))
        if t % MIG_EVERY == MIG_EVERY - 1:                                              # ring migration: best 4 replace the last 4
            bests = [take(new[m], torch.arange(MIG, device=dev)) for m in range(NISL)]
            for m in range(NISL):
                mig = dict(bests[(m - 1) % NISL]); mig["mode"] = torch.full((MIG,), m, dtype=I64, device=dev)
                new[m] = cat(take(new[m], torch.arange(PI - MIG, device=dev)), mig)
        isl = new
    log(f"stopped at gen {t} (last improvement {last_imp}); island restarts {restarts}")
    # v3.6: the per-generation best is one noisy draw; re-score candidates on 5 fresh sampling seeds and pick by mean
    G = cat(*isl); f, _, _ = fitness(ctx, G, seed * 100000 + t, free); fs = f.split(G["cp"].shape[0] // NISL)
    idx = torch.cat([torch.argsort(x)[:8] + m * (G["cp"].shape[0] // NISL) for m, x in enumerate(fs)])
    C = take(G, idx)
    cands = [GG.from_t(pheno(C), i) for i in range(C["cp"].shape[0])] + [best[3]]
    P = GG.to_t(cands); FF, KK, AA = [], [], []
    for r in range(5):
        F_, K_, A_ = (ctx.fitness(P, 900 + r, bs=32) if not free else fit_pheno_free(ctx, P, 900 + r, free)); FF.append(F_); KK.append(K_.float()); AA.append(A_)
    mf = torch.stack(FF).mean(0); j = int(torch.argmin(mf))
    log(f"re-scored {len(cands)} candidates on 5 seeds: pick mean {float(mf[j]):.2f} (k {float(torch.stack(KK).mean(0)[j]):.1f}); single-draw best was {best[0]:.2f}")
    return (float(mf[j]), float(torch.stack(KK).mean(0)[j]), float(torch.stack(AA).mean(0)[j]), cands[j]), hist, restarts

if __name__ == "__main__":
    key, cond = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0; POP = int(sys.argv[4]) if len(sys.argv) > 4 else 768
    if key == "english": key = "English (KJV)"
    tag = f"{key.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')[:40]}__{cond}__{seed}"
    out = R / "data/ga_v3" / f"{tag}.json"; out.parent.mkdir(exist_ok=True)
    t0 = time.time(); log = lambda s: print(f"[{tag}] {s} | {time.time() - t0:.0f}s", flush=True)
    torch.manual_seed(seed); random.seed(seed)
    words = RUN.corpus_words(key)[:35000]
    tr, ho = RUN.split(words, "plain" if cond in ("planted", "plantedfar", "free", "free711") else cond, seed)
    ref, tol = GS.reference(); planted = None
    if cond in ("planted", "plantedfar"):
        if cond == "planted":                     # v3.3: a random decodable scheme from a pool built with the lexicon check; mode = seed % 4
            c0 = Ctx3(tr, ho, ref, tol); gp = torch.Generator(device=dev); gp.manual_seed(7000 + seed)
            fr0 = {}
            for w in tr:
                for ch_ in w: fr0[ch_] = fr0.get(ch_, 0) + 1
            rk0 = [GS.LI[c] for c, _ in sorted(fr0.items(), key=lambda x: -x[1]) if c in GS.LI]; rk0 += [i for i in range(26) if i not in rk0]
            for dm in range(4):                    # v3.4: fall back to the next mode if this mode's pool is empty
                pl = build_pool(c0, (seed + dm) % 4, rk0, gp, log)
                if pl is not None: break
            pl = take(pl, torch.tensor([int(torch.randint(0, pl["cp"].shape[0], (1,), generator=gp, device=dev))], device=dev))
            planted = GG.from_t(pheno(pl), 0)
        else: planted = json.load(open(R / "data/ga_gpu" / f"{tag.split('__')[0]}__plain__0.json"))["genome"]
        c0 = Ctx3(tr, ho, ref, tol) if cond == 'plantedfar' else c0; S, _ = c0.stats(GG.to_t([planted]), c0.st_ho, 5); ref = {n: float(S[0][i]) for i, n in enumerate(NAMES)}
    ctx = Ctx3(tr, ho, ref, tol)
    fr = {}
    for w in tr:
        for ch_ in w: fr[ch_] = fr.get(ch_, 0) + 1
    rank = [GS.LI[c] for c, _ in sorted(fr.items(), key=lambda x: -x[1]) if c in GS.LI]; rank += [i for i in range(26) if i not in rank]
    best, hist, restarts = run(ctx, POP, seed, rank, log, free=("711" if cond == "free711" else cond == "free"))
    acc, sc, med, mean = held_out3(ctx, best[3], ref, tol)
    res = dict(key=key, cond=cond, seed=seed, pop=POP, gens=len(hist), train_words=len(tr), held_words=len(ho), best_train=best[:3], genome=best[3],
               held_decode_acc=acc, held_scores=sc, held_median=med, held_mean=dict(zip(NAMES, mean)), ref=ref, tol=tol, history=hist, restarts=restarts,
               verdict=("(constraint off)" if cond in ("free", "free711") else "INVALID (not invertible)" if acc < 0.95 else "") +
                       (" reproduces" if med >= 11 else " close" if med >= 9 else " fails"))
    if planted: res["planted"] = planted
    json.dump(res, open(out, "w"), indent=1)
    log(f"HELD-OUT decode {acc:.3f}; battery per seed {sc} -> median {med}/12 -> {res['verdict']}")
