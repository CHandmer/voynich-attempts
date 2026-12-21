"""POST-HOC: which earlier words does the transformer use at a word start? Intervention probe.
Train a ctx-256 transformer (stream S; A and B; 3 seeds). For each test word start w_k with k >= 2 (at least two
earlier words in the same line), score its first glyph from the last 64 glyphs of context, under:
  I0 original
  I1 w_{k-1} replaced by a random train word with the same last 3 glyphs (whole previous word beyond its ending)
  I2 w_{k-2} replaced by a random train word (the word before the previous one)
  I3 every word before w_{k-1} in the line replaced by random train words (the rest of the line)
  I4 w_{k-1} replaced by a random train word with the same last 3 glyphs AND the same first glyph
Delta = mean bits(I) - bits(I0); SE across seeds x draws combined with a 400-position block bootstrap.
Random replacements can also hurt by being out of context, so each Delta is an upper bound on reliance.
-> data/out_tf_word_probe.json"""
import sys, json, pathlib, math, random
import numpy as np
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.streams import vms
import longrange as LR
import torch, torch.nn.functional as F
H = 64; SEEDS = 3; DRAWS = 2
res = {}
for lang in ("A", "B"):
    d = vms(lang); te = d["test"]
    trw = [w for w in d["train"].split() if w]
    by3 = defaultdict(list); by3f = defaultdict(list)
    for w in trw: by3[w[-3:]].append(w); by3f[(w[-3:], w[0])].append(w)
    # items: (position i, text before current line, list of earlier words in line)
    items = []; pos = 0
    for line in te.split("\n"):
        ws = line.split(" "); off = pos
        for k, w in enumerate(ws):
            if k >= 2 and w and pos >= H: items.append((off, pos, ws[:k]))
            off += len(w) + 1
        pos += len(line) + 1
    print(lang, "items", len(items), flush=True)
    def ctxs(variant, rng):
        out = []
        for i, ls, prev in items:
            p = list(prev)
            if variant == 1: p[-1] = rng.choice(by3[p[-1][-3:]] or trw)
            elif variant == 2: p[-2] = rng.choice(trw)
            elif variant == 3: p[:-1] = [rng.choice(trw) for _ in p[:-1]]
            elif variant == 4: p[-1] = rng.choice(by3f.get((p[-1][-3:], p[-1][:1])) or by3[p[-1][-3:]] or trw)
            c = (te[max(0, ls - H):ls] + " ".join(p) + " ")[-H:]
            out.append(c)
        return out
    tgt = [te[i] for i, _, _ in items]
    allbits = defaultdict(list)
    for s in range(SEEDS):
        r = LR.transformer_bpc(d["train"], d["val"], te, seed=s, return_model=True); m, idx = r["model"], r["idx"]
        def score(cs):
            out = []
            with torch.no_grad():
                for k in range(0, len(cs), 512):
                    x = torch.tensor([[idx[c] for c in cc] for cc in cs[k:k + 512]], device="cuda")
                    y = torch.tensor([idx[c] for c in tgt[k:k + 512]], device="cuda")
                    with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(x)[:, -1].float()
                    out.append((F.cross_entropy(lo, y, reduction="none") / math.log(2)).cpu().numpy())
            return np.concatenate(out)
        b0 = score(ctxs(0, None)); allbits[0].append(b0)
        for v in (1, 2, 3, 4):
            for dr in range(DRAWS): allbits[v].append(score(ctxs(v, random.Random(1000 * s + 10 * v + dr))) - np.repeat(0, 1))
        del m; torch.cuda.empty_cache()
    base = np.mean(allbits[0], axis=0); rng = np.random.default_rng(0); nb = len(base) // 100
    boots = [np.concatenate([np.arange(b * 100, (b + 1) * 100) for b in rng.integers(0, nb, nb)]) for _ in range(300)]
    r = dict(n=len(items), base=float(base.mean()))
    for v in (1, 2, 3, 4):
        dd = np.mean(allbits[v], axis=0) - base
        # seeds/draws spread: pair each run of v with its seed's base
        per = [x - allbits[0][j // DRAWS] for j, x in enumerate(allbits[v])]
        r[f"I{v}"] = dict(delta=float(dd.mean()), se_boot=float(np.std([dd[b].mean() for b in boots])), sd_runs=float(np.std([p.mean() for p in per], ddof=1)))
        print(f"{lang} I{v}: delta {dd.mean():+.4f}  boot SE {r[f'I{v}']['se_boot']:.4f}  run SD {r[f'I{v}']['sd_runs']:.4f}", flush=True)
    res[lang] = r; json.dump(res, open(R / "data/out_tf_word_probe.json", "w"), indent=1)
