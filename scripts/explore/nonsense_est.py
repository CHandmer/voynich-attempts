"""Registered 2026-12-10 (NOTES, "nonsense estimator v1, context gain"; Casey: "a better and more continuous estimator of nonsense").
Context gain per decoded word = log P(word | preceding rendered text) - log P(word | neutral prefix), Qwen3-8B-Base, + channel term.
Held pages rendered in page order (8 consecutive lines per block). -> reports/nonsense_est.json"""
import sys, os, json, random, time, math, collections, pathlib
import numpy as np, torch
from scipy.stats import spearmanr
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD
R = MD.R; MODEL = os.environ.get("NE_MODEL", str(R / "data/models/qwen3-8b-base")); DUTY = float(os.environ.get("NE_DUTY", 1.0))
BLOCK, PREFIX = 8, "Text:\n"; NBLOCK = 10**6 if os.environ.get("NE_NBLOCK") == "all" else int(os.environ.get("NE_NBLOCK", 40))
MODES = ("each", "collapse", "bracket", "drop", "filler"); FILLER = os.environ.get("NE_FILLER", "blick")

class Scorer:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        self.m = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16).cuda().eval(); self.nc = {}
    @torch.no_grad()
    def span_lps(self, text, spans):
        enc = self.tok(PREFIX + text, return_offsets_mapping=True, return_tensors="pt"); ids = enc["input_ids"].cuda(); off = enc["offset_mapping"][0].tolist()
        t0 = time.time(); lp = torch.log_softmax(self.m(ids).logits[0, :-1].float(), -1).gather(1, ids[0, 1:, None])[:, 0].cpu().numpy()
        torch.cuda.synchronize(); time.sleep(DUTY * (time.time() - t0))
        P = len(PREFIX); owner = np.full(P + len(text) + 1, -1)
        for j, (s, e) in enumerate(spans): owner[P + s:P + e] = j
        out = np.zeros(len(spans))
        for i, (s, e) in enumerate(off[1:]):
            if e > s and owner[e - 1] >= 0: out[owner[e - 1]] += lp[i]
        return out
    def nocontext(self, w):
        if w not in self.nc: self.nc[w] = float(self.span_lps(w, [(0, len(w))])[0])
        return self.nc[w]

def render(lines, key, mode, full=None):
    """blocks of 8 consecutive lines. key: cipher type -> word (decoded, scored). full: optional full plaintext map (unblanked rendering)"""
    blocks = []
    for b in range(0, min(len(lines), BLOCK * NBLOCK), BLOCK):
        txt, spans, words = "", [], []
        for l in lines[b:b + BLOCK]:
            parts = []; gap = False
            for w in l:
                if w in key or full is not None:
                    word = key[w] if w in key else full[w]
                    s = len(txt) + sum(len(x) + 1 for x in parts); parts.append(word)
                    if w in key: spans.append((s, s + len(word))); words.append(word)
                    gap = False
                else:
                    if mode == "each": parts.append("…")
                    elif mode == "filler": parts.append(FILLER)   # 2026-12-12 (Casey): unknown words shown as one neutral nonce word
                    elif mode in ("collapse", "bracket") and not gap: parts.append("…" if mode == "collapse" else "[…]")
                    gap = True
            txt += " ".join(parts) + "\n"
        blocks.append((txt, spans, words))
    return blocks

def channel(lines, key):
    n = collections.Counter(t for l in lines for t in l if t in key); N = collections.Counter()
    for t, c in n.items(): N[key[t]] += c
    return sum(c * math.log(c / N[key[t]]) for t, c in n.items()) / max(1, sum(n.values()))

EST = os.environ.get("NE_EST", "order")   # v2 (2026-12-10): order gain; v1 "context" failed (copying of repeated rare words)
NPERM = int(os.environ.get("NE_NPERM", 2))
def block_score(S, Lb, key, mode, seed):
    """order gain of one block: LL(decoded words in order) - mean LL(decoded words permuted among the decoded slots), same rendering"""
    txt, spans, words = render(Lb, key, mode)[0]
    if not spans: return 0.0, 0
    real = float(S.span_lps(txt, spans).sum()); rng = random.Random(seed); perm = 0.0
    slots = [(i, j) for i, l in enumerate(Lb) for j, w in enumerate(l) if w in key]
    for _ in range(NPERM):
        toks = [Lb[i][j] for i, j in slots]; rng.shuffle(toks); P = [list(l) for l in Lb]
        for (i, j), t in zip(slots, toks): P[i][j] = t
        t2, sp2, _ = render(P, key, mode)[0]; perm += float(S.span_lps(t2, sp2).sum())
    return real - perm / NPERM, len(words)

def block_gains(S, lines, key, mode, full=None):
    if EST == "order" and full is None:
        return [block_score(S, lines[b:b + BLOCK], key, mode, seed=b) for b in range(0, min(len(lines), BLOCK * NBLOCK), BLOCK)]
    out = []
    for txt, spans, words in render(lines, key, mode, full):
        if not spans: out.append((0.0, 0)); continue
        lp = S.span_lps(txt, spans); out.append((float(sum(lp[j] - S.nocontext(w) for j, w in enumerate(words))), len(words)))
    return out

def summarise(bg, ch, B=1000, seed=0):
    g = np.array([a for a, _ in bg]); n = np.array([b for _, b in bg], float); m = g.sum() / n.sum() + ch
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(g), (B, len(g))); bs = g[idx].sum(1) / n[idx].sum(1) + ch
    return float(m), float(bs.std())

def accuracy(lines, key, truth): r = [key[t] == truth[t] for l in lines for t in l if t in key]; return sum(r) / max(1, len(r))

def main():
    S = Scorer(); D = json.load(open(R / "data/mcmc_truthstart_keys.json")); res = {}; rng = random.Random(11)
    for run in D["runs"]:
        name = run["text"][0]; truth = run["truth"]; held = run["held_lines"]; types = list(truth); tk = dict(truth)
        _, full = MD.plant(run["text"][0], run["text"][1], run["seed"]); lm = MD.LM(MD.lm_tokens(run["lm"]))
        r = res[name] = dict(lm=run["lm"])
        # 1. key-free rendering check
        r["render_check"] = {}
        for md in MODES: r["render_check"][md] = summarise(block_gains(S, held, tk, md), 0.0)[0]
        mode = max(MODES, key=lambda md: r["render_check"][md]); r["mode"] = mode
        print(name, "render", {k: round(v, 3) for k, v in r["render_check"].items()}, "->", mode, flush=True)
        score = lambda k: summarise(block_gains(S, held, k, mode), channel(held, k))
        # 2. curve with vocab-drawn wrong entries
        vocab = lm.words; pv = lm.uni
        def wrong(t):
            while True:
                w = vocab[np.searchsorted(np.cumsum(pv), rng.random())]
                if w != truth[t]: return w
        curve = []
        for a in [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]:
            for d in range(1 if a == 1.0 else 3):
                k = dict(tk);
                for t in rng.sample(types, int(round((1 - a) * len(types)))): k[t] = wrong(t)
                m, se = score(k); curve.append(dict(target=a, acc=round(accuracy(held, k, truth), 4), score=round(m, 4), se=round(se, 4)))
        r["curve"] = curve; r["spearman"] = round(float(spearmanr([c["acc"] for c in curve], [c["score"] for c in curve])[0]), 3)
        lo = [c for c in curve if c["acc"] <= 0.35]
        r["low_acc_points"] = [(c["acc"], c["score"], c["se"]) for c in sorted(lo, key=lambda c: c["acc"])]
        print(name, "spearman", r["spearman"], "curve", [(c["acc"], c["score"]) for c in curve], flush=True)
        # chain ends (bigram-fitted keys) for reference
        r["chain_ends"] = {cn: dict(acc=round(accuracy(held, k, truth), 4), score=round(score(k)[0], 4)) for cn, k in run["keys"].items()}
        # 3. single correction moves from two half-right keys (only affected blocks rescored)
        blocks_of = collections.defaultdict(set)
        for bi, b in enumerate(range(0, min(len(held), BLOCK * NBLOCK), BLOCK)):
            for l in held[b:b + BLOCK]:
                for t in l: blocks_of[t].add(bi)
        def per_block(k): return block_gains(S, held, k, mode)
        ups = tot = 0
        for d in range(2):
            k = dict(tk); bad = rng.sample(types, len(types) // 2)
            for t in bad: k[t] = wrong(t)
            base = per_block(k); bch = channel(held, k)
            for t in rng.sample(bad, min(30, len(bad))):
                k2 = dict(k); k2[t] = truth[t]; nb = list(base)
                for bi in sorted(blocks_of[t]): nb[bi] = block_score(S, held[bi * BLOCK:(bi + 1) * BLOCK], k2, mode, seed=bi * BLOCK)
                new = sum(a for a, _ in nb) / max(1, sum(b for _, b in nb)) + channel(held, k2); old = sum(a for a, _ in base) / max(1, sum(b for _, b in base)) + bch
                ups += new > old; tot += 1
        r["correction_moves_up"] = round(ups / max(1, tot), 3); print(name, "correction moves up", r["correction_moves_up"], flush=True)
        # 4. greedy climb from the true key
        k = dict(tk); cur = per_block(k); cur_s = sum(a for a, _ in cur) / sum(b for _, b in cur) + channel(held, k); acc_hist = []; top = vocab[:300]
        for it in range(150):
            t = rng.choice(types); w = rng.choice(top)
            if w == k[t]: continue
            k2 = dict(k); k2[t] = w; nb = list(cur)
            for bi in sorted(blocks_of[t]): nb[bi] = block_score(S, held[bi * BLOCK:(bi + 1) * BLOCK], k2, mode, seed=bi * BLOCK)
            ns = sum(a for a, _ in nb) / max(1, sum(b for _, b in nb)) + channel(held, k2)
            if ns > cur_s: k, cur, cur_s = k2, nb, ns
            if it % 25 == 24: acc_hist.append(round(accuracy(held, k, truth), 4))
        r["greedy_from_truth_acc"] = acc_hist; print(name, "greedy from truth acc", acc_hist, flush=True)
        json.dump(res, open(R / f"reports/nonsense_est_{EST}{os.environ.get('NE_TAG', '')}.json", "w"), indent=1)
    # 5. nulls
    NK = json.load(open(R / "data/null_keys.json")); nulls = {}
    for run in NK:
        k = run["keys"][run["best_chain"]]; held = run["held_lines"]; modes = {res[p]["mode"] for p in res}
        nulls[f"{run['text']} / {run['lm']}"] = {md: round(summarise(block_gains(S, held, k, md), channel(held, k))[0], 4) for md in modes}
        print("null", run["text"], run["lm"], nulls[f"{run['text']} / {run['lm']}"], flush=True)
    res["nulls"] = nulls
    pl = [p for p in res if p != "nulls"]
    tse = {p: [(c["score"], c["se"]) for c in res[p]["curve"] if c["target"] == 1.0][0] for p in pl}
    res["accept"] = dict(spearman_all=all(res[p]["spearman"] >= 0.9 for p in pl), moves_all=all(res[p]["correction_moves_up"] >= 0.7 for p in pl),
                         greedy_all=all(min(res[p]["greedy_from_truth_acc"] or [0]) >= 0.8 for p in pl),
                         nulls_below=all(max(v.values()) < min(0.1, min(t - 3 * se for t, se in tse.values())) for v in nulls.values()))
    res["accepted"] = all(res["accept"].values()); json.dump(res, open(R / f"reports/nonsense_est_{EST}{os.environ.get('NE_TAG', '')}.json", "w"), indent=1)
    print("ACCEPT", res["accept"], res["accepted"])

if __name__ == "__main__": main()
