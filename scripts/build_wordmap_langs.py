"""Dashboard chat #9 + islands fix (2026-11-25): one-letter word maps for Latin, Italian, German, English and Chinese pinyin
(syllable by syllable, toneless), built the same way as the Voynich map in word_structure.py (400 commonest types of the first
35,000 words, an edge for edit distance 1, spring layout seed 3). Also restores W["islands"] from data/out_word_islands.json
(word_structure.py rewrote wordmap.json without it). -> site/data/wordmap.json (keys "langs", "islands"). python -I."""
import sys, json, math, re, pathlib, itertools, collections
import numpy as np, networkx as nx
from rapidfuzz.distance import Levenshtein
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import multilang_stats as M
N, TOP = 35000, 400
def pinyin():
    import bible_families as BF
    from pypinyin import lazy_pinyin
    out = []
    for v in BF.verses(BF.RAW / "Chinese-tok.xml"):
        for w in v.split():
            if re.fullmatch(r"[一-鿿]+", w): out += lazy_pinyin(w)
        if len(out) >= N: break
    return out[:N]
def build(words):
    cnt = collections.Counter(words); top = [w for w, _ in cnt.most_common(TOP)]
    G = nx.Graph(); G.add_nodes_from(top)
    for a, b in itertools.combinations(top, 2):
        if abs(len(a) - len(b)) <= 1 and Levenshtein.distance(a, b, score_cutoff=1) <= 1: G.add_edge(a, b)
    pos = nx.spring_layout(G, seed=3, k=0.9 / math.sqrt(len(top)), iterations=300)
    xs = np.array([pos[w] for w in top]); xs = (xs - xs.min(0)) / np.ptp(xs, 0)
    endc = [c for c, _ in collections.Counter(w[-1] for w in top).most_common(7)]; prec = [c for c, _ in collections.Counter(w[0] for w in top).most_common(7)]
    comp = sorted(nx.connected_components(G), key=len, reverse=True)
    nodes = [dict(w=w, n=cnt[w], x=round(float(x), 4), y=round(float(y), 4), end=("-" + w[-1]) if w[-1] in endc else "other",
                  pre=(w[0] + "-") if w[0] in prec else "other", deg=G.degree(w)) for w, (x, y) in zip(top, xs)]
    return dict(n_tokens=len(words), n_types=len(cnt), nodes=nodes, edges=[[top.index(a), top.index(b)] for a, b in G.edges()],
                giant=len(comp[0]), isolated=sum(1 for c in comp if len(c) == 1), cls=dict(end=["-" + c for c in endc] + ["other"], pre=[c + "-" for c in prec] + ["other"]))
if __name__ == "__main__":
    p = R / "site/data/wordmap.json"; W = json.load(open(p))
    W["islands"] = json.load(open(R / "data/out_word_islands.json"))
    C = M.corpora(10 ** 9); pick = {"Latin": "Latin (Descartes+Pliny)", "Italian": "Italian (Dante)", "German": "German (Faust)", "English": "English (KJV)"}
    L = {k: build(list(C[v])[:N]) for k, v in pick.items()}; L["Chinese pinyin (syllables)"] = build(pinyin())
    W["langs"] = L
    for k, d in L.items(): print(k, d["n_tokens"], "tokens", d["n_types"], "types | top", TOP, "edges", len(d["edges"]), "giant", d["giant"], "isolated", d["isolated"], flush=True)
    json.dump(W, open(p, "w"))
