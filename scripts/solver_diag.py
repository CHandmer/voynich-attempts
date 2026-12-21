"""Menu rank 1, step 0: diagnose why the 2026-11-20 solver (decipher.py) failed stage 4, before building anything new (advisor, 2026-11-30).
Own planted controls only (lat_med_herbal plaintext, as decipher.py); no Voynich text, no GPT bank. Questions:
  D1 objective vs search: is the objective of the TRUE plaintext higher than that of the best decoding found? (found > true -> objective fault)
  D2 oracle segmentation: give the solver the true code-group units (each group one symbol; nulls one symbol each). Does it then solve?
     (yes -> segmentation is the bottleneck)
  D3 the same with 7% OCR-like noise on the oracle units.
Word accuracy on the held-out half is the measure (truth known for all own plants).  python -I solver_diag.py -> data/decipher/diag.json"""
import sys, json, random, time, pathlib
import numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import decipher as D
# GPU duty cycle (host rule: <= 50% SM per process): after every score() call, sleep for 2.0x the time it took (1.2x peaked at 61% SM).
_score = D.score
def _throttled(*a, **k):
    t = time.time(); r = _score(*a, **k); torch.cuda.synchronize(); time.sleep(2.0 * (time.time() - t)); return r
D.score = _throttled
def plant4(words, seed=4, noise=0.0, oracle=False):
    """stage-4 recipe of decipher.encipher; with oracle=True each code group / null is emitted as ONE symbol (true segmentation given)."""
    rng = random.Random(seed); letters = sorted({c for w in words for c in w}); freq = D.Counter("".join(words))
    allc = [(g,) for g in range(20)] + [(a, b) for a in range(20) for b in range(20)]
    singles = rng.sample(allc[:20], 8); doubles = rng.sample(allc[20:], 40); pool = singles + doubles; rng.shuffle(pool)
    code = {c: [pool.pop()] for c in letters}
    for c, _ in freq.most_common(5): code[c].append(pool.pop())
    nulls = [(20,), (21,)]; groups = sorted({g for v in code.values() for g in v} | set(nulls)); gid = {g: i for i, g in enumerate(groups)}
    out, truth = [], []
    for w in words:
        g = []
        for c in w:
            x = rng.choice(code[c]); g += [gid[x]] if oracle else list(x)
            if rng.random() < 0.05: n = rng.choice(nulls); g += [gid[n]] if oracle else list(n)
        if noise:
            K = len(groups) if oracle else 22; h = []
            for x in g:
                r = rng.random()
                if r < noise * 4 / 7: h.append(rng.randrange(K))
                elif r < noise * 5.5 / 7: continue
                elif r < noise: h += [x, rng.randrange(K)]
                else: h.append(x)
            g = h
        if g: out.append(tuple(g)); truth.append(w)
    return out, truth
def true_objective(plain_tr, lm):
    """objective of the true plaintext: identity key over letter symbols, scored exactly as decipher.score scores a decoding"""
    ws = [tuple(lm.ix[c] for c in w if c in lm.ix) for w in plain_tr]; prob = D.Problem(ws, [])
    key = torch.full((1, 2 * prob.U), lm.BOS, device=D.dev, dtype=torch.long); key[0, :prob.U] = torch.tensor(prob.units, device=D.dev).view(-1)
    return float(D.score(key, prob, lm)[0]) / prob.ntok
def run(cw, truth, lm, lex, m, label, out):
    if label in out: print(f"{label}: done earlier, kept", flush=True); return
    h = len(cw) // 2; t0 = time.time(); merges = D.bpe(cw[:h], m) if m else []; prob = D.Problem(cw[:h], merges)
    key, obj = D.anneal(prob, lm, steps=4000); dec = D.decode_words(cw[h:], key, prob, lm)
    acc = float(np.mean([a == b for a, b in zip(dec, truth[h:])])); Lv = D.L_stat(dec, lex)
    tro = true_objective(truth[:h], lm)
    out[label] = dict(m=m, units=prob.U, obj_found=obj, obj_true=tro, word_acc=acc, L=Lv, sample=" ".join(dec[:20]), secs=time.time() - t0)
    print(f"{label:28s} m={m:3d} units {prob.U:4d} obj found {obj:.3f} true {tro:.3f} -> {'OBJECTIVE fault' if obj > tro + 0.01 else 'search short of truth' if obj < tro - 0.01 else 'tie'} | acc {acc:.3f} L {Lv:.3f} ({time.time()-t0:.0f}s) | {out[label]['sample'][:70]}", flush=True)
    json.dump(out, open(D.OUT / "diag.json", "w"), indent=1)
if __name__ == "__main__":
    vul = D.vulgate(); lm = D.LM(vul); lex = D.lexicon(); plain = D.clean(D.corpus("lat_med_herbal"))
    out = json.load(open(D.OUT / "diag.json")) if (D.OUT / "diag.json").exists() else {}   # resume: completed runs are kept
    # order (re-set 2026-11-30 after a lost run, before any D2/D3 result): most informative first
    cw, tr = plant4(plain, noise=0.0, oracle=True); run(cw, tr, lm, lex, 0, "D2 oracle units, no noise", out)
    cw, tr = plant4(plain, noise=0.07, oracle=True); run(cw, tr, lm, lex, 0, "D2 oracle units + noise", out)
    cw, tr = plant4(plain, noise=0.0); run(cw, tr, lm, lex, 20, "D3 glyphs no noise m=20", out)
    cw, tr = plant4(plain, noise=0.07); run(cw, tr, lm, lex, 20, "D1 stage4 BPE m=20", out); run(cw, tr, lm, lex, 40, "D1 stage4 BPE m=40", out)
