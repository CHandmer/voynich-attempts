"""Registered 2026-12-11 (NOTES, "policy + value climb from a poor start"). Policy = bigram-LM Gibbs conditional (top-4 alternatives);
value = v3 order gain (Qwen3-8B) on 20 fixed fit-half blocks + channel term. Start = frequency-rank key. -> reports/climb.json"""
import os, sys, json, random, time, pathlib, collections
os.environ.setdefault("NE_NPERM", "2")
import numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD, nonsense_est as NE
R = MD.R; MINC = 10; STEPS = int(os.environ.get("CL_STEPS", 250)); K = 4; NB = os.environ.get("CL_NB", "20"); NB = NB if NB == "all" else int(NB); MODE = "bracket"
ORACLE = bool(os.environ.get("CL_ORACLE")); SHUF = float(os.environ.get("CL_SHUF", 0)); NULL = os.environ.get("CL_NULL"); OUT = os.environ.get("CL_OUT", "reports/climb.json")
PLANTS = [("fresh:ita", "Italian"), ("fresh:frm", "French"), ("fresh:enm", "English"), ("fresh:lat", "Latin")]
if os.environ.get("CL_ONLY"): PLANTS = [p for p in PLANTS if p[0] == os.environ["CL_ONLY"]]

def held_acc(held, key, truth):
    r = [key[t] == truth[t] for l in held for t in l if t in key]; return round(sum(r) / max(1, len(r)), 4)

def paired(S, held, ka, kb):
    """held order gain of key a minus key b, paired block bootstrap (same blocks, same permutation seeds)"""
    H = held[:NE.BLOCK * 40]; ga = NE.block_gains(S, H, ka, MODE); gb = NE.block_gains(S, H, kb, MODE); ca = NE.channel(H, ka); cb = NE.channel(H, kb)
    a = np.array([x for x, _ in ga]); na = np.array([y for _, y in ga], float); b = np.array([x for x, _ in gb]); nb = np.array([y for _, y in gb], float)
    d = a.sum() / na.sum() + ca - b.sum() / nb.sum() - cb; idx = np.random.default_rng(0).integers(0, len(a), (1000, len(a)))
    bs = a[idx].sum(1) / na[idx].sum(1) - b[idx].sum(1) / nb[idx].sum(1) + ca - cb
    return round(float(d), 4), round(float(bs.std()), 4)

import torch
@torch.no_grad()
def batch_lps(S, items, bs=16, bucket=128):
    """items: [(text, spans)] -> summed log-prob over spans per item. Fixed shapes (batch bs, length rounded up to a multiple of
    `bucket` tokens, short batches filled with copies) so an item's score depends only on its own text (deterministic across batches)."""
    tok = S.tok
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    lens = [len(tok(NE.PREFIX + t)["input_ids"]) for t, _ in items]; groups = collections.defaultdict(list); out = [0.0] * len(items)
    for i, L in enumerate(lens): groups[-(-L // bucket) * bucket].append(i)
    for Lb, idl in groups.items():
        for b0 in range(0, len(idl), bs):
            idxs = idl[b0:b0 + bs]; fill = idxs + [idxs[0]] * (bs - len(idxs)); texts = [NE.PREFIX + items[i][0] for i in fill]
            enc = tok(texts, return_offsets_mapping=True, return_tensors="pt", padding="max_length", max_length=Lb); ids = enc["input_ids"].cuda(); am = enc["attention_mask"].cuda()
            t0 = time.time(); lp = torch.log_softmax(S.m(input_ids=ids, attention_mask=am).logits[:, :-1].float(), -1).gather(2, ids[:, 1:, None])[..., 0].cpu().numpy()
            torch.cuda.synchronize(); time.sleep(NE.DUTY * (time.time() - t0))
            for r, i in enumerate(idxs):
                text, spans = items[i]; P = len(NE.PREFIX); owner = np.full(P + len(text) + 1, -1); off = enc["offset_mapping"][r].tolist(); m = enc["attention_mask"][r].tolist()
                for s_, e_ in spans: owner[P + s_:P + e_] = 1
                out[i] = float(sum(lp[r, k] for k, (s_, e_) in enumerate(off[1:]) if m[k + 1] and e_ > s_ and owner[e_ - 1] >= 0))
    return out

def block_scores(S, jobs):
    """jobs: [(Lb, key, seed)] -> [(order gain, n decoded)], identical construction to NE.block_score, batched"""
    items, meta = [], []
    for Lb, key, seed in jobs:
        txt, spans, words = NE.render(Lb, key, MODE)[0]
        if not spans: meta.append(None); continue
        rng = random.Random(seed); slots = [(i, j) for i, l in enumerate(Lb) for j, w in enumerate(l) if w in key]; base = len(items); items.append((txt, spans))
        for _ in range(NE.NPERM):
            toks = [Lb[i][j] for i, j in slots]; rng.shuffle(toks); P = [list(l) for l in Lb]
            for (i, j), t in zip(slots, toks): P[i][j] = t
            t2, sp2, _ = NE.render(P, key, MODE)[0]; items.append((t2, sp2))
        meta.append((base, len(words)))
    lps = batch_lps(S, items) if items else []
    return [(0.0, 0) if m is None else (lps[m[0]] - sum(lps[m[0] + 1:m[0] + 1 + NE.NPERM]) / NE.NPERM, m[1]) for m in meta]

def run(S, spec, lmspec, out):
    if NULL:
        P = MD.nulls_text(spec); truth = collections.defaultdict(lambda: None)
    else: P, truth = MD.plant(spec, "one-to-one", 5)
    if SHUF:
        r7 = random.Random(7); P = {k: [r7.sample(l, len(l)) if r7.random() < SHUF else list(l) for l in ls] for k, ls in P.items()}
    fit, held = MD.split(P); lm = MD.LM(MD.lm_tokens(lmspec)); V = MD.V
    MD.MINC = MINC; MD.SWAPS = 20
    base = MD.solve(P, lm, seed=5, truth=None if NULL else truth, keep_keys=True)
    fc = collections.Counter(w for l in fit for w in l); types = [w for w, c in fc.most_common() if c >= MINC]; ti = {w: i for i, w in enumerate(types)}; n = len(types)
    pc = collections.Counter((ti[a], ti[b]) for l in fit for a, b in zip(l, l[1:]) if a in ti and b in ti)
    right = [[] for _ in range(n)]; left = [[] for _ in range(n)]; selfc = np.zeros(n)
    for (a, b), c in pc.items():
        if a == b: selfc[a] += c
        else: right[a].append((b, c)); left[b].append((a, c))
    right = [(np.array([u for u, _ in r], int), np.array([c for _, c in r], float)) for r in right]
    left = [(np.array([u for u, _ in r], int), np.array([c for _, c in r], float)) for r in left]
    ucount = np.zeros(n)
    for l in fit:
        for j, w in enumerate(l):
            if w in ti and not (j > 0 and l[j - 1] in ti): ucount[ti[w]] += 1
    nt = np.array([fc[t] for t in types], float); lu = np.log2(lm.uni); L = lm.L
    g = lambda x: np.where(x > 0, x * np.log2(np.maximum(x, 1e-300)), 0.0)
    def policy(f, t):
        N = np.bincount(f, weights=nt, minlength=V); N[f[t]] -= nt[t]
        s = selfc[t] * lm.diag + ucount[t] * lu - (g(N + nt[t]) - g(N))
        u, c = right[t]
        if len(u): s = s + L[:, f[u]] @ c
        u, c = left[t]
        if len(u): s = s + c @ L[f[u], :]
        s[f[t]] = -np.inf; return list(np.argsort(-s)[:K])
    keyof = lambda f: {t: lm.words[f[i]] for i, t in enumerate(types)}
    # value blocks: 20 evenly spaced 8-line fit blocks
    nbl = len(fit) // NE.BLOCK; idx = np.arange(nbl) if NB == "all" else np.linspace(0, nbl - 1, NB).astype(int); BL = [fit[i * NE.BLOCK:(i + 1) * NE.BLOCK] for i in idx]
    tblocks = collections.defaultdict(set)
    for j, b in enumerate(BL):
        for l in b:
            for t in l: tblocks[t].add(j)
    def val(cache, key): return sum(a for a, _ in cache) / max(1, sum(b for _, b in cache)) + NE.channel(fit, key)
    hold = lambda k: NE.summarise(NE.block_gains(S, held[:NE.BLOCK * 40], k, MODE), NE.channel(held[:NE.BLOCK * 40], k))[0]
    f = np.minimum(np.arange(n), V - 1); key = keyof(f); cache = block_scores(S, [(b, key, j) for j, b in enumerate(BL)]) if NB == "all" else [NE.block_score(S, b, key, MODE, seed=j) for j, b in enumerate(BL)]; cur = val(cache, key)
    offered = collections.Counter(); offer_log = []
    rng = np.random.default_rng(5); w = nt / nt.sum(); hist = [dict(step=0, value=round(cur, 4), held_acc=held_acc(held, key, truth) if not NULL else None, held_gain=round(hold(key), 4))]; acc_moves = 0
    t0 = time.time()
    for step in range(1, STEPS + 1):
        t = int(rng.choice(n, p=w)); best = (cur, None, None, None)
        cands = [lm.words[x] for x in policy(f, t)]
        if ORACLE: cands = [c for c in cands if c != truth[types[t]]][:K - 1] + ([truth[types[t]]] if key[types[t]] != truth[types[t]] else [])
        vals = {}
        if NB == "all":
            K2 = []
            for word in cands: k2 = dict(key); k2[types[t]] = word; K2.append(k2)
            jl = sorted(tblocks[types[t]]); sc = block_scores(S, [(BL[j], k2, j) for k2 in K2 for j in jl])
            for ci, (word, k2) in enumerate(zip(cands, K2)):
                c2 = list(cache)
                for q, j in enumerate(jl): c2[j] = sc[ci * len(jl) + q]
                v2 = val(c2, k2); vals[word] = v2
                if v2 > best[0]: best = (v2, k2, c2, word)
        else:
            for word in cands:
                k2 = dict(key); k2[types[t]] = word; c2 = list(cache)
                for j in tblocks[types[t]]: c2[j] = NE.block_score(S, BL[j], k2, MODE, seed=j)
                v2 = val(c2, k2)
                if v2 > best[0]: best = (v2, k2, c2, word)
        if not NULL and truth[types[t]] in cands:
            offered["accepted" if best[3] == truth[types[t]] else "rejected"] += 1
            if truth[types[t]] in vals: offer_log.append(dict(step=step, tokens=int(nt[t]), d_true=round(vals[truth[types[t]]] - cur, 5), d_best_other=round(max([v for wd, v in vals.items() if wd != truth[types[t]]] or [float("nan")]) - cur, 5)))
        elif not NULL and key[types[t]] == truth[types[t]]: offered["already_correct"] += 1
        if best[1] is not None:
            cur, key, cache = best[0], best[1], best[2]; f = f.copy(); f[t] = lm.ix.get(best[3], V - 1); acc_moves += 1
        if step % 50 == 0:
            hist.append(dict(step=step, value=round(cur, 4), held_acc=held_acc(held, key, truth) if not NULL else None, held_gain=round(hold(key), 4), accepted=acc_moves, minutes=round((time.time() - t0) / 60, 1)))
            print(spec, hist[-1], flush=True)
    bkey = base["keys"][base["best_chain"]]
    if NULL:
        out[spec] = dict(null=True, lm=lmspec, types_mapped=n, history=hist, held_order_gain=dict(rank_start=round(hold(keyof(np.minimum(np.arange(n), V - 1))), 4), bigram_only=round(hold(bkey), 4), climb=round(hold(key), 4)),
                         climb_se=round(NE.summarise(NE.block_gains(S, held[:NE.BLOCK * 40], key, MODE), NE.channel(held[:NE.BLOCK * 40], key))[1], 4))
        print(spec, {k: v for k, v in out[spec].items() if k != "history"}, flush=True); return
    tk = {t: truth[t] for t in types}
    tfull = None
    if NB == "all":
        tc = block_scores(S, [(b, tk, j) for j, b in enumerate(BL)]); tfull = round(val(tc, tk), 4)
    out[spec] = dict(truth_offered=dict(offered), offer_log=offer_log, full_fit_value=dict(truth=tfull, climb=round(cur, 4)), final_key=key, shuf=SHUF, truth_minus_bigram=paired(S, held, tk, bkey), truth_minus_climb=paired(S, held, tk, key), oracle=ORACLE, n_blocks=NB, lm=lmspec, types_mapped=n, fit_tokens=sum(map(len, fit)), held_tokens=sum(map(len, held)), held_coverage=base["held_coverage"],
                     rank_start_held_acc=hist[0]["held_acc"], bigram_only_held_acc=base["held_accuracy"], climb_held_acc=hist[-1]["held_acc"], history=hist,
                     held_order_gain=dict(truth=round(hold({t: truth[t] for t in types}), 4), rank_start=round(hold(keyof(np.minimum(np.arange(n), V - 1))), 4),
                                          bigram_only=round(hold(bkey), 4), climb=round(hold(key), 4)))
    print(spec, {k: v for k, v in out[spec].items() if k != "history"}, flush=True)

if __name__ == "__main__":
    S = NE.Scorer(); out = {}
    for spec, lmspec in ([(NULL, "Latin")] if NULL else PLANTS):
        run(S, spec, lmspec, out); json.dump(out, open(R / OUT, "w"), indent=1, default=float)
    if NULL: sys.exit(0)
    ok1 = sum(v["climb_held_acc"] - v["rank_start_held_acc"] >= 0.15 for v in out.values()); ok2 = sum(v["climb_held_acc"] > v["bigram_only_held_acc"] for v in out.values())
    out["verdict"] = dict(gain_ge_015=ok1, beats_bigram=ok2, success=ok1 >= 3 and ok2 >= 3); json.dump(out, open(R / OUT, "w"), indent=1, default=float)
    print("VERDICT", out["verdict"])
