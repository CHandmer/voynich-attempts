"""POST-HOC (not pre-registered): where does the transformer beat the best n-gram on held-out text?
Per-character gain = NLL_ngram - NLL_transformer, grouped by (a) position of the word in its line, (b) whether the
word occurs in the training vocabulary, (c) both. VMS vs Italian vs English."""
import sys, json, pathlib, math
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
import longrange as LR
def per_char_ngram(kn, tr, te):
    full = tr[-(kn.N - 1):] + te; off = kn.N - 1
    return np.array([-math.log2(kn.prob(full[i - kn.N + 1:i], full[i])) for i in range(off, len(full))])
def annotate(te, vocab):
    lines = te.split("\n"); info = []; prev = []
    for li, line in enumerate(lines):
        ws = line.split(" ") if line else []
        recent = set(w for l in prev[-3:] for w in l)
        for wi, w in enumerate(ws):
            pos = "first" if wi == 0 else "last" if wi == len(ws) - 1 else "middle"
            cp = "in-train-vocab" if w in vocab else "unseen-word"
            info += [(pos, cp)] * len(w)
            info.append(("space" if wi < len(ws) - 1 else "newline", "-"))
        if not ws: info.append(("newline", "-"))
        prev.append(ws)
    return info[:len(te)]
res = {}
for name, blocks in [("VMS", LR.vms_blocks()), ("Italian", None), ("English", None)]:
    if blocks is None:
        f = {"Italian": "pg1012.txt", "English": "pg10.txt"}[name]; total = sum(len(b) for _, b in LR.vms_blocks())
        blocks = LR.lang_blocks(f, total)
    tr, va, te = LR.join(blocks, {"train"}), LR.join(blocks, {"val"}), LR.join(blocks, {"test"})
    ngs = {n: LR.KN(tr, n).bpc(te, prefix=tr[-(n - 1):]) for n in range(3, 8)}; nbest = min(ngs, key=ngs.get)
    ng = per_char_ngram(LR.KN(tr, nbest), tr, te)
    tf = np.nanmean([LR.transformer_bpc(tr, va, te, seed=s, per_char=True)["per_char"] for s in range(2)], axis=0)
    vocab = set(tr.split()); info = annotate(te, vocab); ok = ~np.isnan(tf); gain = ng - tf
    out = dict(best_n=nbest, total_gain=float(np.nanmean(gain)), groups={})
    keys = sorted(set(info))
    for k in keys:
        msk = np.array([x == k for x in info]) & ok
        out["groups"][" / ".join(k)] = dict(chars=int(msk.sum()), frac_chars=float(msk.mean()), mean_gain=float(gain[msk].mean()),
                                           share_of_gain=float(gain[msk].sum() / np.nansum(gain[ok])))
    res[name] = out
    print(f"\n{name}: best n={nbest}, mean gain {out['total_gain']:.3f} bits/char")
    for k, v in out["groups"].items(): print(f"  {k:26s} chars {v['frac_chars']:.2f}  gain/char {v['mean_gain']:+.3f}  share {v['share_of_gain']:+.2f}")
json.dump(res, open(R / "data/out_longrange_diagnose_vocab.json", "w"), indent=1)
