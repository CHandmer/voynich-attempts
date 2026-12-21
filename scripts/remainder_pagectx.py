"""Exploratory 2026-12-14 (NOTES; v2: swap the previous page's ending for another page's ending, since newline padding is out of distribution): do the transformers' wins near the top of a page come from reading the previous page in the stream?
Saved seed-20/21 big4-config models; each half-A word scored with its normal 256-char context vs the context cut at the page start."""
import sys, json, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import context_split as CS, dialect_label as DL, glm as G, torch
from vms.streams import vms
ref = vms(); dl = DL.streams(); lab = {k: dl[k][1] for k in ("train", "val", "test")}; D = R / "data"
P = G.load(); e = G.stream(P["val"]); S = ref["val"]; LB = lab["val"]; c6 = np.load(D / "glm_cp6_val_bits.npy")
assert G.stream(P["val"])[0] == S, "streams differ"
pstart = {}; pend = {}
for a, n, c, pi in e[2]: pstart.setdefault(pi, a); pend[pi] = a + n
import random; rng = random.Random(0)
CTX = 256; cases = []
for a, n, c, pi in e[2]:
    if pi % 2: continue
    st = pstart[pi]
    if a + n - CTX - 1 >= st: continue   # context never reaches the previous page
    full = S[:a + n]; need = max(0, CTX + 1 - (a + n - st))
    q = rng.choice([x for x in pstart if x not in (pi, pi - 1) and pstart[x] >= need])   # another page's ENDING (in-distribution swap)
    qe = pend[q]; cut = S[qe - need:qe] + S[st:a + n]; lc = LB[qe - need:qe] + LB[st:a + n]
    lf = LB[:a + n]
    full = "\n" * max(0, CTX + 1 - len(full)) + full; lf = LB[0] * max(0, CTX + 1 - len(lf)) + lf
    cases.append((a, n, pi, full, lf, cut, lc))
print("affected words", len(cases), flush=True)
def score(res, which):
    m, idx, nV = res["model"], res["idx"], res["nV"]; out = np.zeros(len(cases))
    with torch.no_grad():
        for b in range(0, len(cases), 256):
            cs = cases[b:b + 256]; sq = [(c[3], c[4]) if which == "full" else (c[5], c[6]) for c in cs]
            X = torch.tensor([[idx[ch] + nV * int(l, 36) for ch, l in zip(s[-CTX - 1:-1], lb[-CTX - 1:-1])] for s, lb in sq], device="cuda")
            Y = torch.tensor([[idx[ch] for ch in s[-CTX:]] for s, lb in sq], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(X).float()
            nll = torch.nn.functional.cross_entropy(lo.reshape(-1, lo.shape[-1]), Y.reshape(-1), reduction="none").view(len(cs), CTX) / np.log(2)
            for j, c in enumerate(cs): out[b + j] = nll[j, CTX - c[1]:].sum().item()
    return out
pf, pc = [], []
for s in (20, 21):
    r = CS.run(ref["train"], ref["test"], ref["val"], s, "full", per_char=False, labs=(lab["train"], lab["test"], lab["val"]), d=256, L=6, keep_model=True, init_state=D / f"big4_full_seed{s}.pt")
    pf.append(2.0 ** -score(r, "full")); pc.append(2.0 ** -score(r, "cut")); del r; torch.cuda.empty_cache()
bf = -np.log2(np.mean(pf, 0)); bc = -np.log2(np.mean(pc, 0)); g6 = np.array([c6[a:a + n].sum() for a, n, *_ in cases])
line = []
for a, n, pi, *_ in cases: line.append(S[pstart[pi]:a].count("\n"))
line = np.array(line); res = dict(words=len(cases))
for name, msk in (("all affected", line >= 0), ("page's first line", line == 0), ("lines 2-3", (line >= 1) & (line <= 2)), ("line 4+", line >= 3)):
    k = int(msk.sum())
    if k: res[name] = dict(words=k, tf_full=float(bf[msk].mean()), tf_cut=float(bc[msk].mean()), cost_of_cutting=float((bc - bf)[msk].mean()), cp6=float(g6[msk].mean()),
                           cp6_minus_tf_full=float((g6 - bf)[msk].mean()), cp6_minus_tf_cut=float((g6 - bc)[msk].mean()))
nA = sum(1 for s_ in e[2] if s_[3] % 2 == 0); res["halfA_words"] = nA
res["share_of_halfA_gap_from_prev_page"] = float((bc - bf).sum() / nA)
json.dump(res, open(R / "reports/remainder_pagectx_swap.json", "w"), indent=1); print(json.dumps(res, indent=1))
