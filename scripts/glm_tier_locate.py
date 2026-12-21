"""Free locate (NOTES 2026-12-02, advisor): where the CP4 previous-word and rest-of-line tier residuals sit, per position.
Per character, tier residual r = (tf_prev_tier - tf_tier) - (named_prev_tier - named_tier) (bits the black box gains at that tier and the
named model doesn't). Split by position in word (separator = 'sep'), word index in line, target glyph, previous word already on the page.
Needs data/glm_tier_cp4_*_val.npy from glm_tiers.py --cp4. -> data/out_glm_tier_locate.json"""
import sys, json, pathlib, numpy as np
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import glm as G
D = R / "data"; P = G.load(); e = G.stream(P["val"]); text = e[0]
nb = {k: np.load(D / f"glm_tier_cp4_{k}_val.npy").astype(float) for k in ["spell", "prev", "line"]}
tb = {k: np.load(D / f"glm_floor_{f}_val.npy").astype(float) for k, f in [("spell", "word4"), ("prev", "word24"), ("line", "line4")]}
ok = np.ones(len(text), bool)
for v in tb.values(): ok &= ~np.isnan(v)
r = {"prev": (tb["spell"] - tb["prev"]) - (nb["spell"] - nb["prev"]), "line": (tb["prev"] - tb["line"]) - (nb["prev"] - nb["line"])}
pos = np.zeros(len(text), object); wix = np.zeros(len(text), int); seen = np.zeros(len(text), bool)
for f, ls in P["val"]:
    pass
cur_pi = None; onpage = set(); prevw = None
for a, n, c, pi in e[2]:
    if pi != cur_pi: cur_pi = pi; onpage = set(); prevw = None; wi = 0
    w = text[a:a + n - 1]
    if c != "L": wi = 0; prevw = None
    for j in range(n): pos[a + j] = "sep" if j == n - 1 else min(j, 5); wix[a + j] = min(wi, 4); seen[a + j] = prevw in onpage if prevw else False
    if prevw: onpage.add(prevw)
    prevw = w; wi += 1
nw = len(e[2]); res = {}
for tier in ["prev", "line"]:
    out = {}
    for name, key in [("pos_in_word", pos), ("word_in_line", wix), ("target", np.array(list(text), object)), ("prev_word_seen_on_page", seen)]:
        A = defaultdict(float); N = defaultdict(int)
        for i in np.where(ok)[0]: A[key[i]] += r[tier][i]; N[key[i]] += 1
        out[name] = sorted(((str(k), round(A[k] / nw, 4), N[k], round(A[k] / N[k], 4)) for k in A), key=lambda x: -x[1])[:12]
    res[tier] = out; print(tier, "total per word %.3f" % (r[tier][ok].sum() / nw))
    for k, v in out.items(): print("  ", k, v[:8])
json.dump(res, open(D / "out_glm_tier_locate.json", "w"), indent=1)
