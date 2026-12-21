"""POST-HOC (advisor, 2026-11-21): is the negative mean z(>=3) partly mechanical (page shares sum to 1)? Topic structure would leave a positive TAIL
of form-unrelated pairs even with a negative mean. Share of d>=3 pairs whose association exceeds that pair's own 99th percentile over 100 page shuffles
(expected 1% under the null). -> data/out_coloc_tail.json"""
import sys, json, pathlib, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
from rapidfuzz.process import cdist
from rapidfuzz.distance import Levenshtein
import colocality as CL, multilang_stats as M, shootout as SH
rng = np.random.default_rng(0)
def tail(pages, name, nnull=100):
    pages = [p for p in pages if len(p) >= 60]; cnt = Counter(w for p in pages for w in p); T = [w for w, c in cnt.items() if c >= 15]; ix = {w: i for i, w in enumerate(T)}
    sizes = np.array([len(p) for p in pages])
    def assoc(pp):
        X = np.zeros((len(T), len(pp)))
        for j, p in enumerate(pp):
            for w in p:
                if w in ix: X[ix[w], j] += 1
        X /= sizes[None, :]; X -= X.mean(1, keepdims=True); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12; return X @ X.T
    iu = np.triu_indices(len(T), 1); dv = cdist(T, T, scorer=Levenshtein.distance, workers=8)[iu]; m = dv >= 3
    real = assoc(pages)[iu][m]; flat = np.array([w for p in pages for w in p]); N = []
    for _ in range(nnull): rng.shuffle(flat); N.append(assoc(np.split(flat, np.cumsum(sizes)[:-1]))[iu][m])
    N = np.array(N); q99 = np.percentile(N, 99, axis=0); q01 = np.percentile(N, 1, axis=0)
    r = dict(pairs=int(m.sum()), share_above_p99=float((real > q99).mean()), share_below_p01=float((real < q01).mean()))
    print(f"{name:34s} d>=3 pairs {r['pairs']:6d} | above own p99: {100 * r['share_above_p99']:5.2f}%   below own p1: {100 * r['share_below_p01']:5.2f}%   (null 1% each)", flush=True); return r
own = json.load(open(R / "data/ocr/own_transcription.json"))
P = [p for p in ([w for _, t in own[sc] for w in t.split() if w and "?" not in w] for sc in sorted(own)) if len(p) >= 60]
isB = lambda p: sum(w.endswith("edy") for w in p) / len(p) >= 0.05; E = CL.enc_pages(P); seq = [len(p) for p in P]; OUT = {}
OUT["VMS own A"] = tail([e for e, p in zip(E, P) if not isB(p)], "VMS own A"); OUT["VMS own B"] = tail([e for e, p in zip(E, P) if isB(p)], "VMS own B")
C = M.corpora(10 ** 9)
for k in ["Latin (Descartes+Pliny)", "English (KJV)", "Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Italian (Dante)", "Old Catalan (cat_med)", "Middle High German (gmh)"]:
    w = [x for x in C[k] if x][:35000]; pg, i = [], 0
    while i < len(w): n = seq[len(pg) % len(seq)]; pg.append(w[i:i + n]); i += n
    OUT[k] = tail(pg, k[:34])
OUT["G2"] = tail(CL.enc_pages([[w for l in v for w in l] for s in range(3) for v in SH.GENS["G2 self-citation"](s).values()]), "G2 self-citation")
json.dump(OUT, open(R / "data/out_coloc_tail.json", "w"), indent=1)
