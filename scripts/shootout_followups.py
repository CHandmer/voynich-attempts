"""POST-HOC checks on the shootout write-up (after review, 2026-11-18).
1. novel vs in-vocabulary held-out tokens: h2, line-end, cross-space coupling; sample of v4 novel() vs real OOV words.
3. S11 scale: near (prev 3 lines) vs far = same page >10 lines away / other page same Currier lang / any page.
4. S10 source: v3 with neither reduplication nor page vocabulary.
-> data/out_shootout_followups.json"""
import sys, json, pathlib, random, math
from collections import Counter
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import shootout as S
from vms.battery import battery, _jsd, _mi_excess
out = {}
VOC = set(S.UNI); rng = random.Random(0)
# ---- 1
HL = [l for v in S.HELD.values() for l in v]
def h2(words):
    s = " ".join(words); c1 = Counter(s); n = len(s); h1 = -sum(v / n * math.log2(v / n) for v in c1.values())
    c2 = Counter(zip(s, s[1:])); n2 = n - 1; return -sum(v / n2 * math.log2(v / n2) for v in c2.values()) - h1
oov = [w for l in HL for w in l if w not in VOC]; inv = [w for l in HL for w in l if w in VOC]
inv_s = rng.sample(inv, len(oov))
r1 = dict(oov_rate=len(oov) / (len(oov) + len(inv)), h2_oov=h2(oov), h2_inv_matched=h2(inv_s),
          len_oov=float(np.mean([len(w) for w in oov])), len_inv=float(np.mean([len(w) for w in inv])))
# line-end: last glyph distribution of line-final vs mid words, separately for OOV/INV words
for tag, test in (("oov", lambda w: w not in VOC), ("inv", lambda w: w in VOC)):
    E, M = Counter(), Counter(); PS, PM = Counter(), Counter(); pairs = []
    for l in HL:
        if len(l) < 3: continue
        if test(l[-1]): E[l[-1][-1]] += 1
        for w in l[1:-1]:
            if test(w): M[w[-1]] += 1
        for a, b in zip(l, l[1:]):
            if test(b): pairs.append((a[-1], b[0]))
    r1[f"line_end_jsd_{tag}"] = _jsd(E, M); r1[f"n_line_end_{tag}"] = sum(E.values())
    # cross-space MI: prev last glyph -> this word's first glyph, restricted to this-word in class; shuffle null
    def mi(p):
        c = Counter(p); n = sum(c.values()); a, b = Counter(), Counter()
        for (x, y), v in c.items(): a[x] += v; b[y] += v
        return sum(v / n * math.log2(v * n / (a[x] * b[y])) for (x, y), v in c.items())
    xs = [a for a, _ in pairs]; ys = [b for _, b in pairs]; nulls = []
    for _ in range(20): ys2 = ys[:]; rng.shuffle(ys2); nulls.append(mi(list(zip(xs, ys2))))
    r1[f"cross_mi_{tag}"] = mi(pairs) - float(np.mean(nulls)); r1[f"n_pairs_{tag}"] = len(pairs)
# subsample inv pairs to oov size for fair cross-MI (MI bias depends on n)
import minimal_model_v4 as M4
r1["novel_samples"] = [M4.novel(random.Random(i), "q2") for i in range(30)]
r1["real_oov_samples"] = rng.sample(oov, 30)
r1["h2_novel_sampler"] = h2([M4.novel(random.Random(1000 + i), "q2") for i in range(len(oov))])
out["novel"] = r1
# ---- 3
pages = S.HELD; keys = [k for k, v in pages.items() if len(v) > 3]
def s11(far_mode):
    near = far = tot = 0; r = random.Random(5)
    for k in keys:
        ls = pages[k]
        if far_mode == "same_page_far": pass
        elif far_mode == "same_lang": others = [o for o in keys if o != k and S.LANG[o] == S.LANG[k]]
        else: others = [o for o in keys if o != k]
        for j in range(3, len(ls)):
            if far_mode == "same_page_far":
                cand = [s for s in range(len(ls) - 2) if abs(s - j) > 10]
                if not cand: continue
                st = r.choice(cand); pf = set(w for l in ls[st:st + 3] for w in l)
            else:
                if not others: continue
                o = pages[r.choice(others)]; st = r.randrange(0, len(o) - 2); pf = set(w for l in o[st:st + 3] for w in l)
            pn = set(w for l in ls[j - 3:j] for w in l)
            for w in ls[j]:
                if len(w) < 3: continue
                tot += 1; near += w in pn; far += w in pf
    return dict(ratio=(near / tot) / (far / tot), n=tot)
out["S11_scale"] = {m: s11(m) for m in ("same_page_far", "same_lang", "any_page")}
# ---- 4
import minimal_model_v3 as M3
alpha = json.load(open(R / "data/out_minimal_model_v3.json"))["alpha"]
v = {}
for name, kw in {"neither": dict(redup=0.0, use_page=False), "page only": dict(redup=0.0), "redup only": dict(use_page=False)}.items():
    v[name] = float(np.mean([battery(M3.gen(S.shape(random.Random(s)), s, alpha=alpha, **kw), seed=s)["S10_redup"] for s in range(3)]))
out["S10_source"] = v
json.dump(out, open(R / "data/out_shootout_followups.json", "w"), indent=1)
print(json.dumps({k: (v if k != "novel" else {a: b for a, b in v.items() if "samples" not in a}) for k, v in out.items()}, indent=1))
print("novel:", " ".join(r1["novel_samples"])); print("real OOV:", " ".join(r1["real_oov_samples"]))
