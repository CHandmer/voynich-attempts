"""Descriptive (NOTES 2026-11-21): islands in the one-edit word network, VMS vs Latin/Italian/German; merged into site/data/wordmap.json."""
import sys, json, pathlib, numpy as np, networkx as nx
from collections import Counter
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import multilang_stats as M
UN = ["cth", "ckh", "cph", "cfh", "ch", "sh"]
def enc(w):
    for i, u in enumerate(UN): w = w.replace(u, chr(0x100 + i))
    return w
def comps(words, minf, e=lambda x: x):
    c = Counter(words); T = [w for w, n in c.items() if n >= minf]
    Dm = cdist([e(w) for w in T], [e(w) for w in T], scorer=Levenshtein.distance, score_cutoff=1, workers=16, dtype=np.int32)
    G = nx.Graph(); G.add_nodes_from(range(len(T))); ii, jj = np.where(np.triu(Dm <= 1, 1)); G.add_edges_from(zip(ii, jj))
    cs = sorted(nx.connected_components(G), key=len, reverse=True); tok = sum(c[w] for w in T)
    return dict(types=len(T), giant=len(cs[0]), giant_tok=sum(c[T[i]] for i in cs[0]) / tok, isolated=sum(len(x) == 1 for x in cs),
                islands=sum(len(x) > 1 for x in cs[1:]), iso_words=sorted([T[next(iter(x))] for x in cs if len(x) == 1], key=lambda w: -c[w])[:20])
C = M.corpora(10 ** 9)
rows = {"Voynich": comps(M.vms_words("own"), 2, enc)}
for k, name in (("Latin", "Latin (Descartes+Pliny)"), ("Italian", "Italian (Dante)"), ("German", "German (Faust)")): rows[k] = comps(C[name][:35000], 2)
json.dump(rows, open(R / "data/out_word_islands.json", "w"), indent=1)
p = R / "site/data/wordmap.json"; W = json.load(open(p)); W["islands"] = rows; json.dump(W, open(p, "w"))
for k, r in rows.items(): print(k, {a: b for a, b in r.items() if a != "iso_words"})
