"""Where the ENSEMBLE beats CP5 (registered NOTES 2026-12-03 before running; advisor correction). D = CP5 loss - retrained big4 ensemble loss
per character (the ensemble demonstrates that much is predictable). Context-only cells: prefix length 0..8+, last glyph, word-so-far
is a complete train word, previous word's train frequency, PLUS how often the word-so-far occurs as a word PREFIX in train
(0 / 1-9 / 10-99 / 100+). Page-bootstrap CIs. Reading rules: if D at prefix length 0 has CI covering 0, 'how words start is fully named
relative to the ensemble'. If D concentrates on prefix-count bands 0 and 1-9 -> the ensemble generalises across similar spellings;
on 100+ -> it uses context outside the word. -> data/out_glm_seedsplit3.json"""
import sys, json, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G
from glm_seedsplit import boot
D_ = R / "data"; P = G.load(); e = G.stream(P["val"]); text = e[0]
S = np.array([np.load(D_ / f"glm_seed_big4_s{s}_val.npy") for s in range(4)], float); ens = -np.log2(np.mean(2.0 ** -S, axis=0))
cp5 = np.load(D_ / "glm_cp5_val_bits.npy").astype(float); Dv = cp5 - ens; ok = ~np.isnan(ens)
tr = Counter(); pc = Counter(); te = G.stream(P["train"])
for a, n, c, pi in te[2]:
    w = te[0][a:a + n - 1]; tr[w] += 1
    for j in range(len(w) + 1): pc[w[:j]] += 1
fb = lambda k: "0" if k == 0 else "1-9" if k <= 9 else "10+"
pb = lambda k: "0" if k == 0 else "1-9" if k <= 9 else "10-99" if k <= 99 else "100+"
keys = {k: np.zeros(len(text), object) for k in ("prefix_len", "last_glyph", "prefix_is_train_word", "prev_word_freq", "prefix_train_count")}
page = np.zeros(len(text), int); wp = []; cur = None
for a, n, c, pi in e[2]:
    if pi != cur: cur = pi; prev = None
    if c != "L": prev = None
    w = text[a:a + n - 1]
    for j in range(n):
        i = a + j; pre = w[:j]; page[i] = pi; keys["prefix_len"][i] = str(min(j, 8)); keys["last_glyph"][i] = pre[-1:] or "^"
        keys["prefix_is_train_word"][i] = "no" if not pre or tr[pre] == 0 else ("1-9" if tr[pre] <= 9 else "10+")
        keys["prev_word_freq"][i] = "none" if prev is None else fb(tr[prev]); keys["prefix_train_count"][i] = "start" if j == 0 else pb(pc[pre])
    prev = w; wp.append(pi)
nwp = Counter(wp); nw = len(e[2]); res = dict(n_words=nw, D_total=float(Dv[ok].sum() / nw), cells={})
for kname, key in keys.items():
    cells = {}
    for cell in sorted(set(key[ok])):
        m = ok & (key == cell); vb = defaultdict(float)
        for i in np.where(m)[0]: vb[page[i]] += Dv[i]
        for p in nwp: vb.setdefault(p, 0.0)
        cells[cell] = dict(D=float(Dv[m].sum() / nw), ci=boot(vb, nwp), chars=int(m.sum()), per_char=float(Dv[m].mean()))
    res["cells"][kname] = cells; print(kname, json.dumps({k: (round(v["D"], 4), [round(x, 3) for x in v["ci"]], round(v["per_char"], 3)) for k, v in cells.items()}), flush=True)
c0 = res["cells"]["prefix_len"]["0"]; res["word_start_fully_named"] = bool(c0["ci"][0] <= 0 <= c0["ci"][1])
print("total", res["D_total"], "start fully named", res["word_start_fully_named"]); json.dump(res, open(D_ / "out_glm_seedsplit3.json", "w"), indent=1)
