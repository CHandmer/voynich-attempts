"""Registered 2026-12-10 (NOTES, "neural scorer acceptance test"). Does a frozen local multilingual LM (Qwen3-1.7B-Base)
rank the TRUE word key above the keys the bigram scorer prefers, and track accuracy monotonically, on cross-text plants?
Input: data/mcmc_truthstart_keys.json (saved by mcmc_dict.py --truthstart). -> reports/neural_scorer.json"""
import sys, os, json, random, time, pathlib
import numpy as np, torch
from scipy.stats import spearmanr
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE / "rings"), str(HERE.parent)]
import mcmc_dict as MD
R = MD.R; MODEL = os.environ.get("NS_MODEL", str(R / "data/models/qwen3-1.7b-base")); DUTY = float(os.environ.get("NS_DUTY", 1.0))
BLOCK, NBLOCK, PREFIX = 8, 40, "Text:\n"

def load_model():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, torch_dtype=torch.bfloat16).cuda().eval()
    return tok, m

@torch.no_grad()
def score_texts(tok, m, items):
    """items: list of (text, [(start, end) spans of decoded words]) -> list of (sum logprob over decoded words, n words)"""
    out = []
    for text, spans in items:
        enc = tok(PREFIX + text, return_offsets_mapping=True, return_tensors="pt")
        ids = enc["input_ids"].cuda(); off = enc["offset_mapping"][0].tolist()
        t0 = time.time(); lp = torch.log_softmax(m(ids).logits[0, :-1].float(), -1).gather(1, ids[0, 1:, None])[:, 0].cpu().numpy()
        torch.cuda.synchronize(); dt = time.time() - t0; time.sleep(DUTY * dt)   # duty throttle: GPU busy <= 1/(1+DUTY)
        P = len(PREFIX); mask = np.zeros(P + len(text) + 1, bool)
        for st, en in spans: mask[P + st:P + en] = True
        tot = float(sum(lp[i] for i, (st, en) in enumerate(off[1:]) if en > st and mask[en - 1]))
        out.append((tot, len(spans)))
    return out

def render(lines, key):
    items = []
    for b in range(0, min(len(lines), BLOCK * NBLOCK), BLOCK):
        txt = ""; spans = []
        for l in lines[b:b + BLOCK]:
            ws = []
            for w in l:
                if w in key:
                    s = len(txt) + sum(len(x) + 1 for x in ws); ws.append(key[w]); spans.append((s, s + len(key[w])))
                else: ws.append("…")
            txt += " ".join(ws) + "\n"
        items.append((txt, spans))
    return items

def accuracy(lines, key, truth): r = [key[t] == truth[t] for l in lines for t in l if t in key]; return sum(r) / max(1, len(r))

def channel(lines, key):
    """MLE many-to-one channel term (nats per decoded word): sum_t n_t ln(n_t / N_f(t)); 0 for a one-to-one key"""
    import collections, math
    n = collections.Counter(t for l in lines for t in l if t in key); N = collections.Counter()
    for t, c in n.items(): N[key[t]] += c
    return sum(c * math.log(c / N[key[t]]) for t, c in n.items()) / max(1, sum(n.values()))

def boot(diff_blocks, B=2000, seed=0):
    rng = np.random.default_rng(seed); x = np.array(diff_blocks); idx = rng.integers(0, len(x), (B, len(x)))
    return [round(float(np.percentile(x[idx].mean(1), q)), 4) for q in (2.5, 97.5)]

def main():
    # amendment 2026-12-10 (advisor, before reading anything into the 1.7B run): channel term, paired block bootstrap, sanity baselines
    D = json.load(open(R / "data/mcmc_truthstart_keys.json")); tok, m = load_model(); res = {}
    for run in D["runs"]:
        name = run["text"][0]; truth = run["truth"]; held = [l for l in run["held_lines"] if len(l) >= 3]
        rng = random.Random(7); random.Random(3).shuffle(held); held = held[:BLOCK * NBLOCK]
        types = list(truth); true_key = {t: truth[t] for t in types}
        keys = {"truth": true_key}
        for cn, k in run["keys"].items(): keys["chain: " + cn + (" [bigram-best]" if cn == run["best_chain"] else "")] = k
        for acc in (0.9, 0.7, 0.5, 0.3, 0.1):
            for d in range(3):
                sub = rng.sample(types, int(round((1 - acc) * len(types)))); vals = [true_key[t] for t in sub]; rng.shuffle(vals)
                k = dict(true_key); k.update(zip(sub, vals)); keys[f"perturb {acc} #{d}"] = k
        lm = MD.LM(MD.lm_tokens(run["lm"])); rows = {}; blocks = {}
        for kn, k in keys.items():
            sc = score_texts(tok, m, render(held, k)); blocks[kn] = [a / max(1, b) for a, b in sc]
            s_ = sum(a for a, _ in sc) / max(1, sum(b for _, b in sc)); ch = channel(held, k)
            fi = {t: lm.ix.get(w) for t, w in k.items()}; bb = [lm.L[fi[a], fi[b]] for l in held for a, b in zip(l, l[1:]) if fi.get(a) is not None and fi.get(b) is not None]
            rows[kn] = dict(acc=round(accuracy(held, k, truth), 4), neural=round(float(s_), 4), channel_nats=round(ch, 4), neural_ch=round(float(s_ + ch), 4),
                            bigram=round(float(np.mean(bb)), 4) if bb else None, bigram_ch=round(float(np.mean(bb) + ch / np.log(2)), 4) if bb else None)
        # sanity on the true key: unblanked context, within-line shuffle, unigram baseline
        _, full = MD.plant(run["text"][0], run["text"][1], run["seed"])
        lines_full = held
        def render_full(lines, key, full):
            items = []
            for b in range(0, len(lines), BLOCK):
                txt = ""; spans = []
                for l in lines[b:b + BLOCK]:
                    ws = []
                    for w in l:
                        s0 = len(txt) + sum(len(x) + 1 for x in ws); ws.append(full[w])
                        if w in key: spans.append((s0, s0 + len(full[w])))
                    txt += " ".join(ws) + "\n"
                items.append((txt, spans))
            return items
        sc = score_texts(tok, m, render_full(held, true_key, full)); unbl = sum(a for a, _ in sc) / sum(b for _, b in sc)
        r2 = random.Random(5); sh = [r2.sample(l, len(l)) for l in held]
        sc = score_texts(tok, m, render(sh, true_key)); shuf = sum(a for a, _ in sc) / sum(b for _, b in sc)
        uni = np.mean([np.log(lm.uni[lm.ix[true_key[t]]]) for l in held for t in l if t in true_key and true_key[t] in lm.ix])
        P = [v for kn, v in rows.items() if kn.startswith("perturb") or kn == "truth"]
        chains = {kn: v for kn, v in rows.items() if kn.startswith("chain")}
        res[name] = dict(lm=run["lm"], rows=rows,
                         sanity_truth=dict(blanked=rows["truth"]["neural"], unblanked_context=round(float(unbl), 4), blanked_shuffled_within_line=round(float(shuf), 4), unigram_baseline_nats=round(float(uni), 4)),
                         truth_minus_chain_neural_ch={kn: dict(diff=round(rows["truth"]["neural_ch"] - v["neural_ch"], 4),
                                                               ci95=boot([a - b + rows["truth"]["channel_nats"] - v["channel_nats"] for a, b in zip(blocks["truth"], blocks[kn])])) for kn, v in chains.items()},
                         neural_ch_truth_beats_all_chains=all(rows["truth"]["neural_ch"] > v["neural_ch"] for v in chains.values()),
                         bigram_ch_truth_beats_all_chains=all(rows["truth"]["bigram_ch"] > v["bigram_ch"] for v in chains.values()),
                         spearman_neural=round(float(spearmanr([p["acc"] for p in P], [p["neural"] for p in P])[0]), 3),
                         spearman_bigram=round(float(spearmanr([p["acc"] for p in P], [p["bigram"] for p in P])[0]), 3))
        r = res[name]; print(name, json.dumps({k: r[k] for k in ("sanity_truth", "truth_minus_chain_neural_ch", "neural_ch_truth_beats_all_chains", "bigram_ch_truth_beats_all_chains", "spearman_neural")}), flush=True)
    cross = [k for k in res if k != "dev:German"]
    res["accepted"] = all(res[k]["neural_ch_truth_beats_all_chains"] and res[k]["spearman_neural"] >= 0.9 for k in cross); res["model"] = MODEL
    json.dump(res, open(R / os.environ.get("NS_OUT", "reports/neural_scorer.json"), "w"), indent=1)
    print("ACCEPTED", res["accepted"])

if __name__ == "__main__": main()
