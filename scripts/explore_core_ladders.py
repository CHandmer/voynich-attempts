"""EXPLORATORY (Casey 2026-11-22: "If we rip off the prefixes and suffixes, do the word ladders still connect?").
Strip the hand-decomposition prefix/suffix (word_structure.dec) and rebuild the one-edit graph over glyph units, on cores alone.
Also: which slot carries the single edit between one-edit word pairs. Crude language analogue: Latin with first letter and last 2 letters stripped.
-> data/out_core_ladders.json"""
import sys, json, pathlib, numpy as np, networkx as nx
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import multilang_stats as M
from zodiac_variants import units
import importlib.util
src = open(R / "scripts/word_structure.py").read(); ns = {}
ns = {"units": units}; exec(src[src.index("PRE = ["):src.index("def jsd")], ns); dec = ns["dec"]
def graph(items, minc):
    cnt = Counter(items); T = [t for t, c in cnt.items() if c >= minc]
    inv = sorted({u for t in T for u in t}); e = {u: chr(0x4e00 + i) for i, u in enumerate(inv)}; S = ["".join(e[u] for u in t) for t in T]
    Dm = cdist(S, S, scorer=Levenshtein.distance, score_cutoff=1, workers=16, dtype=np.int8); i, j = np.where(np.triu(Dm == 1, 1))
    G = nx.Graph(); G.add_nodes_from(range(len(T))); G.add_edges_from(zip(i, j))
    comp = max(nx.connected_components(G), key=len) if len(T) else set()
    tok = sum(cnt[T[k]] for k in comp) / sum(cnt[t] for t in T)
    deg = np.array([d for _, d in G.degree()])
    return dict(types=len(T), giant_types=len(comp) / max(1, len(T)), giant_tokens=tok, mean_degree=float(deg.mean()), isolated=float((deg == 0).mean())), T, G
OUT = {}
V = [w for w in M.vms_words("own") if "?" not in w]
D3 = [dec(units(w)) for w in V]
for minc in (1, 2, 5):
    w, T, G = graph([tuple(units(x)) for x in V], minc); c, Tc, Gc = graph([d[1] for d in D3 if d[1]], minc)
    OUT[f"VMS minc{minc}"] = dict(words=w, cores=c)
    print(f"VMS (count >= {minc}): WORDS {w['types']} types, giant {w['giant_types']:.2f} of types / {w['giant_tokens']:.2f} of tokens, mean degree {w['mean_degree']:.1f} | "
          f"CORES {c['types']} types, giant {c['giant_types']:.2f} / {c['giant_tokens']:.2f}, mean degree {c['mean_degree']:.1f}, isolated {c['isolated']:.2f}", flush=True)
# which slot carries the edit, for one-edit word pairs (types with count >= 2)
w, T, G = graph([tuple(units(x)) for x in V], 2); dd = {t: dec(t) for t in T}; slots = Counter()
for a, b in G.edges():
    pa, ca, sa = dd[T[a]]; pb, cb, sb = dd[T[b]]
    k = ("prefix" if pa != pb else "") + ("core" if ca != cb else "") + ("suffix" if sa != sb else "")
    slots[k or "same parse"] += 1
n = sum(slots.values()); OUT["edit_slot"] = {k: v / n for k, v in slots.items()}
print("one-edit word pairs, which parts differ:", {k: round(v / n, 3) for k, v in slots.most_common()}, flush=True)
# core-only ladder distance: how many core types are reachable from the most common core
c, Tc, Gc = graph([d[1] for d in D3 if d[1]], 2); cc = Counter(d[1] for d in D3 if d[1])
top = max(range(len(Tc)), key=lambda k: cc[Tc[k]]); sp = nx.single_source_shortest_path_length(Gc, top)
hist = Counter(sp.values()); OUT["core_hops_from_top"] = {"core": "".join(Tc[top]), "hops": dict(hist)}
print(f"from the commonest core '{''.join(Tc[top])}': reachable cores by hop count {dict(sorted(hist.items()))}", flush=True)
# crude language analogue
C = M.corpora(10 ** 9)
for k in ["Latin (Descartes+Pliny)", "Italian (Dante)"]:
    L = [x for x in C[k] if x][:len(V)]
    w2, _, _ = graph([tuple(x) for x in L], 2); c2, _, _ = graph([tuple(x[1:-2]) for x in L if len(x) >= 4], 2)
    OUT[k] = dict(words=w2, cores=c2)
    print(f"{k[:24]:24s} (count >= 2): WORDS giant {w2['giant_types']:.2f}/{w2['giant_tokens']:.2f}, degree {w2['mean_degree']:.1f} | 'CORES' (strip 1st letter, last 2) {c2['types']} types, giant {c2['giant_types']:.2f}/{c2['giant_tokens']:.2f}, degree {c2['mean_degree']:.1f}", flush=True)
json.dump(OUT, open(R / "data/out_core_ladders.json", "w"), indent=1, default=str)
# null: same number of distinct core types, same length distribution, units drawn from the cores' unit frequencies
import random
rng = random.Random(0); cc = Counter(d[1] for d in D3 if d[1]); Tc2 = [t for t, c in cc.items() if c >= 2]
uf = Counter(u for t in Tc2 for u in t); us, uw = list(uf), list(uf.values()); lens = [len(t) for t in Tc2]
for rep in range(3):
    S = set()
    while len(S) < len(Tc2): S.add(tuple(rng.choices(us, weights=uw, k=rng.choice(lens))))
    nr, _, _ = graph(list(S), 1)
    OUT[f"null_cores_{rep}"] = nr
    print(f"null cores (random, same lengths and unit frequencies) rep {rep}: {nr['types']} types, giant {nr['giant_types']:.2f}, mean degree {nr['mean_degree']:.1f}, isolated {nr['isolated']:.2f}", flush=True)
print("VMS core length mean", np.mean(lens), flush=True)
json.dump(OUT, open(R / "data/out_core_ladders.json", "w"), indent=1, default=str)
