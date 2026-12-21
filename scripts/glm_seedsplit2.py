"""Context-only re-cut of B (registered NOTES 2026-12-03 before running; advisor correction: train_freq, new_or_repeat and 'sep' cells were
defined by the OUTCOME, so no input can aim at them). Keys known before the character is written:
  prefix length 0..8+ (separator and glyph targets pooled); last glyph of the prefix ('^' = none); word-so-far is a complete TRAIN word
  (no / 1-9 / 10+); previous word's train frequency band (none / 0 / 1-9 / 10+).
(CP5's own confidence band was suggested but needs full predictive distributions, which were not saved; dropped, declared.)
Same pocket rule (B >= 0.02 per val word, page-bootstrap CI > 0), plus: the sign must be positive in each of the 4 seeds separately.
No pocket -> 'rule-naming exhausted at this data size'. -> data/out_glm_seedsplit2.json"""
import sys, json, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
from glm_seedsplit import boot
D = R / "data"; P = G.load(); e = G.stream(P["val"]); text = e[0]
S = np.array([np.load(D / f"glm_seed_big4_s{s}_val.npy") for s in range(4)], float); cp5 = np.load(D / "glm_cp5_val_bits.npy").astype(float)
ms = S.mean(0); B = cp5 - ms; Bs = cp5[None] - S; ok = ~np.isnan(ms)
tr = Counter(); te = G.stream(P["train"])
for a, n, c, pi in te[2]: tr[te[0][a:a + n - 1]] += 1
fb = lambda k: "0" if k == 0 else "1-9" if k <= 9 else "10+"
keys = {k: np.zeros(len(text), object) for k in ("prefix_len", "last_glyph", "prefix_is_train_word", "prev_word_freq")}
page = np.zeros(len(text), int); wp = []; cur = None
for a, n, c, pi in e[2]:
    if pi != cur: cur = pi; prev = None
    if c != "L": prev = None
    w = text[a:a + n - 1]
    for j in range(n):
        i = a + j; pre = w[:j]; page[i] = pi; keys["prefix_len"][i] = str(min(j, 8)); keys["last_glyph"][i] = pre[-1:] or "^"
        keys["prefix_is_train_word"][i] = "no" if not pre or tr[pre] == 0 else ("1-9" if tr[pre] <= 9 else "10+")
        keys["prev_word_freq"][i] = "none" if prev is None else fb(tr[prev])
    prev = w; wp.append(pi)
nwp = Counter(wp); nw = len(e[2]); res = dict(n_words=nw, B_total=float(B[ok].sum() / nw), cells={}, pockets=[]); ncell = 0
for kname, key in keys.items():
    cells = {}
    for cell in sorted(set(key[ok])):
        m = ok & (key == cell); vb = defaultdict(float)
        for i in np.where(m)[0]: vb[page[i]] += B[i]
        for p in nwp: vb.setdefault(p, 0.0)
        per_seed = [float(Bs[s][m].sum() / nw) for s in range(4)]; ncell += 1
        cells[cell] = dict(B=float(B[m].sum() / nw), B_ci=boot(vb, nwp), per_seed=per_seed, chars=int(m.sum()))
        if cells[cell]["B"] >= 0.02 and cells[cell]["B_ci"][0] > 0 and all(x > 0 for x in per_seed): res["pockets"].append(f"{kname}={cell}")
    res["cells"][kname] = cells; print(kname, json.dumps({k: (round(v["B"], 4), [round(x, 3) for x in v["B_ci"]]) for k, v in cells.items()}), flush=True)
res["n_cells"] = ncell; res["verdict"] = ("context pocket(s): round 13 aims there" if res["pockets"] else "rule-naming exhausted at this data size")
print(res["pockets"], res["verdict"], ncell); json.dump(res, open(D / "out_glm_seedsplit2.json", "w"), indent=1)
