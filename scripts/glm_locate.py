"""Locate the unnamed cross-word context (advisor 2026-12-02; descriptive, val only, saved arrays).
u_t = (word-only TF - full TF) - (named spell+LF - named CP2) per character. Split by recency of the local string, word index, hand, section."""
import sys, json, re, pathlib, numpy as np
from collections import defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import glm as G
from vms.ivtff import parse
D = R / "data"; P = G.load(); e = G.stream(P["val"])
ns, nf, tw, tf = [np.load(D / f"{f}.npy").astype(np.float64) for f in ["glm_spellLF_val_bits", "glm_cp2t_val_bits", "glm_floor_word4_val", "glm_floor_big4_val"]]
ok = ~(np.isnan(tw) | np.isnan(tf)); u = (tw - tf) - (ns - nf); nw = len(e[2])
props = {}
for l in parse(R / "data/raw/ZL3b-n.txt"): props.setdefault(l.page, l.props)
txt = e[0]; cls = {}; pgof = {}
for a, n, c, pi in e[2]:
    for t in range(a, a + n): cls[t] = c; pgof[t] = pi
pstart = {}
for t in range(len(txt)): pstart.setdefault(pgof.get(t), t)
folios = [f for f, _ in P["val"]]
A = defaultdict(lambda: [0.0, 0])
def add(k, v): A[k][0] += v; A[k][1] += 1
for t, r in enumerate(e[1]):
    if not ok[t] or cls.get(t) != "L": continue
    cur = r[0]; s4 = txt[max(0, t - 3):t + 1]                     # last 3 chars + true char
    near = s4 in txt[max(0, t - 250):t - 3]; page = s4 in txt[pstart[pgof[t]]:max(pstart[pgof[t]], t - 250)]
    rec = "recent250" if near else ("earlier_on_page" if page else "not_on_page")
    pr = props.get(folios[pgof[t]], {})
    pos = "sep" if txt[t] in " \n" else ("p0-1" if len(cur) < 2 else "p2+")
    for k in (f"rec:{rec}", f"rec×pos:{rec}|{pos}", f"wi:{min(r[2], 6)}", f"hand:{pr.get('H', '?')}", f"sect:{pr.get('I', '?')}", f"lang:{pr.get('L', '?')}"): add(k, u[t])
out = {k: dict(per_word=v[0] / nw, per_char=v[0] / v[1], n=v[1]) for k, v in sorted(A.items())}
for k, v in out.items(): print(f"{k:34s} n {v['n']:6d}  per char {v['per_char']:+.3f}  share/word {v['per_word']:+.3f}")
json.dump(out, open(D / "out_glm_locate.json", "w"), indent=1)
