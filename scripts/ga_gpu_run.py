"""GPU-scaled genetic search over the ga_scheme family (same family, fitness, constraint and held-out score; registered in NOTES).
usage: ga_gpu_run.py <corpus key or 'latin'> <condition: plain|gibberish|shuffled|planted> [seed] [pop] [gens]  -> data/ga_gpu/<tag>.json"""
import sys, json, math, random, time, pathlib
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import ga_scheme as GS, ga_gpu as GG
from vms.battery import NAMES
dev = GG.dev
import os; torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GA_MEMFRAC", "0.12")))   # Casey 2026-11-22: stay under half the GPU (one worker at a time: a single worker measured 50-59% SM)
def corpus_words(key):
    if key == "latin": key = "Medieval Latin (herbal / natural-history register) (lat_med_herbal)"
    if key == "italian": key = "Italian (Dante)"
    if key.startswith("bible:"):
        import bible_corpus as BC; return GS.clean(BC.words(key[6:]))
    import multilang_stats as M; return GS.clean(M.corpora(10 ** 9)[key])
def split(words, cond, seed):
    cut = int(0.6 * len(words)); tr, ho = words[:cut], words[cut:]
    if cond == "gibberish":
        import decipher; tr = ["".join(x) for x in decipher.gibberish(tr, seed=1)]; ho = ["".join(x) for x in decipher.gibberish(ho, seed=2)]
    if cond == "shuffled":
        r = random.Random(5); tr, ho = tr[:], ho[:]; r.shuffle(tr); r.shuffle(ho)
    return tr, ho
class Ctx:
    def __init__(self, tr, ho, ref, tol, T=GS.T):
        self.T = T; self.L = GG.Layout12k(T)
        self.P = GG.Plain(); self.st_tr = self.P.build(tr); h = len(tr) // 2; self.st_d = self.P.build(tr[:h]); self.st_t = self.P.build(tr[h:])
        self.st_ho = self.P.build(ho); self.arr = self.P.arrays()
        self.nd = int(max(v.numel() for v in self.st_d.values()) * 1.4) + 10; self.lay_d = GG.layout(self.nd)
        self.nd2 = int(max(v.numel() for v in self.st_tr.values()) * 1.4) + 10; self.lay_d2 = GG.layout(self.nd2)
        self.ref = torch.tensor([ref[n] for n in NAMES], device=dev); self.tol = torch.tensor([tol[n] for n in NAMES], device=dev)
    def stats(self, G, streams, seed):
        gen = torch.Generator(device=dev); gen.manual_seed(seed); e = GG.encode(G, streams, self.arr, self.L.lay, self.T, gen)
        buf, ln = GG.chars(G, e, self.T); r = GG.battery_gpu(buf, ln, e["h"], self.L, gen)
        full = e["valid"].sum(1) >= int(0.95 * self.T)
        return torch.stack([r[n] for n in NAMES], 1), full
    def fitness(self, G, seed, bs=64):   # fits the 20% GPU-memory cap
        F, K, A = [], [], []
        for i in range(0, G["mode"].shape[0], bs):
            g = {k: v[i:i + bs] for k, v in G.items()}
            S, full = self.stats(g, self.st_tr, seed); d = (S - self.ref).abs() / self.tol
            d = torch.nan_to_num(d, nan=5.0).clamp(max=5); f = d.sum(1); k = (d <= 1).sum(1)
            acc = GG.decode_acc(g, self.st_d, self.st_t, self.arr, self.lay_d, self.nd, self.L.lay, self.T)
            f = torch.where(acc < 0.95, 60 + (0.95 - acc) * 100, f); f = torch.where(full, f, torch.full_like(f, 99.0)); k = torch.where(acc < 0.95, 0, k)
            F.append(f); K.append(k); A.append(acc)
        return torch.cat(F), torch.cat(K), torch.cat(A)
def mutate_t(G, rate, gen):
    B = G["mode"].shape[0]; H = {k: v.clone() for k, v in G.items()}
    for k, n in GS.SIZES.items():
        m = torch.rand(B, generator=gen, device=dev) < rate * 4; H[k] = torch.where(m, torch.randint(0, n, (B,), generator=gen, device=dev), H[k])
    m = torch.rand(H["ctx"].shape, generator=gen, device=dev) < rate * 2; H["ctx"] = H["ctx"] ^ m
    for k, n in GS.TSIZE.items():
        m = torch.rand((B, 26), generator=gen, device=dev) < rate; new = torch.randint(0, n, (B, 26), generator=gen, device=dev)
        if k.endswith("a"): new = torch.where(torch.rand((B, 26), generator=gen, device=dev) < 0.5, new, -1)
        H[k] = torch.where(m, new, H[k])
    return H
def cross_t(A, B_, gen):
    out = {}
    for k in A:
        m = torch.rand(A[k].shape, generator=gen, device=dev) < 0.5; out[k] = torch.where(m, A[k], B_[k])
    return out
def take(G, idx): return {k: v[idx] for k, v in G.items()}
def run_ga(ctx, init, gens, seed, log):
    gen = torch.Generator(device=dev); gen.manual_seed(seed); G = GG.to_t(init); POP = len(init); ELITE = max(8, POP // 20); best = None; hist = []
    for t in range(gens):
        f, k, a = ctx.fitness(G, seed * 100000 + t)
        o = torch.argsort(f); bi = int(o[0])
        if best is None or float(f[bi]) < best[0]: best = (float(f[bi]), int(k[bi]), float(a[bi]), GG.from_t(G, bi))
        hist.append(dict(gen=t, best=float(f[bi]), k=int(k[bi]), acc=float(a[bi]), median=float(f.median())))
        if t % 20 == 0 or t == gens - 1: log(f"gen {t:4d} best {float(f[bi]):.2f} ({int(k[bi])}/12, decode {float(a[bi]):.3f}) median {float(f.median()):.2f}")
        c = torch.randint(0, POP, (2, POP - ELITE, 3), generator=gen, device=dev); w = torch.gather(f.expand(2, -1), 1, c.reshape(2, -1)).reshape(c.shape)
        pa = c[0].gather(1, w[0].argmin(1, keepdim=True)).squeeze(1); pb = c[1].gather(1, w[1].argmin(1, keepdim=True)).squeeze(1)
        kids = mutate_t(cross_t(take(G, pa), take(G, pb), gen), 0.01, gen); el = take(G, o[:ELITE])
        G = {k_: torch.cat([el[k_], kids[k_]]) for k_ in G}
    return best, hist
def held_out(ctx, g, ref, tol):
    G = GG.to_t([g]); acc = float(GG.decode_acc(G, ctx.st_tr, ctx.st_ho, ctx.arr, ctx.lay_d2, ctx.nd2, ctx.L.lay, ctx.T)[0]); sc, runs = [], []
    for s in range(5):
        S, _ = ctx.stats(GG.to_t([g] * 1), ctx.st_ho, 500 + s); d = ((S[0] - ctx.ref).abs() / ctx.tol); sc.append(int((d <= 1).sum())); runs.append(S[0].tolist())
    return acc, sc, float(np.median(sc)), np.mean(runs, 0).tolist()
if __name__ == "__main__":
    key, cond = sys.argv[1], sys.argv[2]; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    POP = int(sys.argv[4]) if len(sys.argv) > 4 else 2048; GENS = int(sys.argv[5]) if len(sys.argv) > 5 else 400
    tag = f"{key.replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '')[:40]}__{cond}__{seed}"; out = R / "data/ga_gpu" / f"{tag}.json"; out.parent.mkdir(exist_ok=True)
    t0 = time.time(); log = lambda s: print(f"[{tag}] {s} | {time.time() - t0:.0f}s", flush=True)
    words = corpus_words(key)[:35000]   # AMENDMENT (before any v2 result): first 35k words, the project convention
    tr, ho = split(words, "plain" if cond == "planted" else cond, seed)
    ref, tol = GS.reference() if not hasattr(GS, "_REF") else GS._REF
    planted = None
    if cond == "planted":
        planted = GS.valid_random(3000 + seed, ho[:len(ho) // 2], ho[len(ho) // 2:]); c0 = Ctx(tr, ho, ref, tol); S, _ = c0.stats(GG.to_t([planted]), c0.st_ho, 5)
        ref = {n: float(S[0][i]) for i, n in enumerate(NAMES)}
    ctx = Ctx(tr, ho, ref, tol)
    fr = {}
    for w in tr:
        for ch_ in w: fr[ch_] = fr.get(ch_, 0) + 1
    rank = [GS.LI[c] for c, _ in sorted(fr.items(), key=lambda x: -x[1]) if c in GS.LI]; rank += [i for i in range(26) if i not in rank]
    rng = random.Random(seed); init = [GS.rand_genome(rng, rank) for _ in range(POP)]
    best, hist = run_ga(ctx, init, GENS, seed, log)
    acc, sc, med, mean = held_out(ctx, best[3], ref, tol)
    res = dict(key=key, cond=cond, seed=seed, pop=POP, gens=GENS, train_words=len(tr), held_words=len(ho), best_train=best[:3], genome=best[3],
               held_decode_acc=acc, held_scores=sc, held_median=med, held_mean=dict(zip(NAMES, mean)), ref=ref, tol=tol, history=hist,
               verdict="INVALID (not invertible)" if acc < 0.95 else "reproduces" if med >= 11 else "close" if med >= 9 else "fails")
    if planted:
        res["planted"] = planted; g = best[3]
        res["gene_agreement"] = {k: float(np.mean([a == b for a, b in zip(g[k], planted[k])])) if isinstance(g[k], list) else float(g[k] == planted[k]) for k in g}
    json.dump(res, open(out, "w"), indent=1)
    log(f"HELD-OUT decode {acc:.3f}; battery per seed {sc} -> median {med}/12 -> {res['verdict']}")
