"""POST-HOC: where does the transformer beat KN-4? Per-glyph loss difference (KN4 - TF, bits; positive = TF better) on
held-out VMS A and B (stream S), grouped by target glyph, previous glyph, position in line, word index, page-repeat.
-> data/out_residual.json"""
import sys, json, pathlib, math
import numpy as np
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.streams import vms
import longrange as LR
out = {}
for lang in ("A", "B"):
    d = vms(lang); te = d["test"]
    tfv = np.nanmean([LR.transformer_bpc(d["train"], d["val"], te, seed=s, per_char=True)["per_char"] for s in range(2)], axis=0)
    kn = LR.KN(d["train"], 4); full = d["train"][-3:] + te
    knv = np.array([-math.log2(kn.prob(full[i - 3:i], full[i])) for i in range(3, len(full))])
    delta = knv - tfv; ok = ~np.isnan(delta)
    # annotations
    lines = te.split("\n"); ann = []
    pos = 0; seen_page = set()
    for line in lines:
        words = line.split(" "); wi = 0; ci = 0; wstart = 0
        for j, ch in enumerate(line + "\n"):
            if ch == " ": wi += 1
            cur_word = words[min(wi, len(words) - 1)]
            ann.append(dict(g=ch, prev=line[j - 1] if j else "^", lpos=min(j // 8, 8), widx=min(wi, 8), wlen=len(cur_word)))
        pos += len(line) + 1
    ann = ann[:len(te)]
    tot = float(np.nansum(delta)); n = int(ok.sum())
    r = dict(mean_delta=float(np.nanmean(delta)), total=tot, n=n)
    for key in ("g", "prev", "lpos", "widx"):
        g = defaultdict(list)
        for a, dl in zip(ann, delta):
            if not np.isnan(dl): g[a[key]].append(dl)
        r[key] = sorted([dict(k=str(k), n=len(v), mean=float(np.mean(v)), share=float(np.sum(v) / tot)) for k, v in g.items()], key=lambda x: -x["share"])
    out[lang] = r
    print(f"== Currier {lang}: mean KN4-TF {r['mean_delta']:.3f} bits/glyph over {n} glyphs")
    for key in ("g", "prev", "lpos", "widx"):
        print(" by", key, " ".join(f"{x['k'].replace(chr(10),'⏎').replace(' ','␣')}:{x['mean']:+.2f}({x['share']*100:.0f}%)" for x in r[key][:10]))
json.dump(out, open(R / "data/out_residual.json", "w"), indent=1)
