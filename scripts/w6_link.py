"""Free link check (NOTES 2026-12-03, advisor): does the ensemble's lead over CP5 (D, val) depend on the previous word's prefix-length
class (core_syllable.dec: 0 / 1 / 2+ glyphs; line-first = 'none'), crossed with position in the current word (0, 1-2, 3+)?
Reading: flat across prev-prefix classes (CIs overlapping, spread < 0.01 bits/word within each position band) -> W6 and the
scoreboard remainder are not the same thing. -> data/out_w6_link.json"""
import sys, json, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R), str(R / "scripts")]
import glm as G, core_syllable as CS, census as C
from glm_seedsplit import boot
C.set_text_class("VMS")
D_ = R / "data"; P = G.load(); e = G.stream(P["val"]); text = e[0]
S = np.array([np.load(D_ / f"glm_seed_big4_s{s}_val.npy") for s in range(4)], float); ens = -np.log2(np.mean(2.0 ** -S, axis=0))
Dv = np.load(D_ / "glm_cp5_val_bits.npy").astype(float) - ens; ok = ~np.isnan(ens)
def pcls(w):
    if w is None: return "none"
    p = CS.dec(w)[0]; n = len(C.glyphs(p)) if p else 0; return str(min(n, 2)) if n < 2 else "2+"
key = np.zeros(len(text), object); page = np.zeros(len(text), int); wp = []; cur = None
for a, n, c, pi in e[2]:
    if pi != cur: cur = pi; prev = None
    if c != "L": prev = None
    w = text[a:a + n - 1]; pc = pcls(prev)
    for j in range(n): key[a + j] = pc + "|" + ("0" if j == 0 else "1-2" if j <= 2 else "3+"); page[a + j] = pi
    prev = w; wp.append(pi)
nwp = Counter(wp); nw = len(e[2]); res = {}
for k in sorted(set(key[ok])):
    m = ok & (key == k); vb = defaultdict(float)
    for i in np.where(m)[0]: vb[page[i]] += Dv[i]
    for p in nwp: vb.setdefault(p, 0.0)
    res[k] = dict(D=float(Dv[m].sum() / nw), ci=boot(vb, nwp), per_char=float(Dv[m].mean()), chars=int(m.sum()))
for pos in ("0", "1-2", "3+"):
    print(pos, {k.split("|")[0]: (round(v["D"], 4), round(v["per_char"], 3), [round(x, 3) for x in v["ci"]]) for k, v in res.items() if k.endswith("|" + pos)})
json.dump(res, open(D_ / "out_w6_link.json", "w"), indent=1)
