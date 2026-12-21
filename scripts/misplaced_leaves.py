"""Pre-registered (NOTES.md, exploratory): misplaced-leaf scan on own OCR. -> data/out_misplaced_leaves.json"""
import json, re, pathlib
import numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
OCR = json.load(open(D / "ocr/site_ocr.json")); lt = defaultdict(Counter)
for f, rows in OCR.items():
    m = re.match(r"f(\d+)[rv]", f)
    if m:
        for _, t, *_ in rows: lt[int(m[1])].update(w for w in re.split(r"[.\s,]+", t) if len(w) > 2)
leaves = sorted(n for n, c in lt.items() if sum(c.values()) >= 60)
vocab = sorted({w for n in leaves for w in lt[n]}); vi = {w: i for i, w in enumerate(vocab)}
X = np.zeros((len(leaves), len(vocab)))
for i, n in enumerate(leaves):
    for w, v in lt[n].items(): X[i, vi[w]] = np.sqrt(v)
X /= np.linalg.norm(X, axis=1, keepdims=True); S = X @ X.T; N = len(leaves)
def score(order, pos):
    """I for the leaf at position pos of `order` (a list of leaf indices)"""
    a = order[pos]; win = lambda c: [order[j] for j in range(max(0, c - 5), min(N, c + 6)) if order[j] != a]
    own = S[a, win(pos)].mean(); best, arg = -1, None
    for c in range(N):
        if abs(c - pos) > 10:
            v = S[a, win(c)].mean()
            if v > best: best, arg = v, c
    return best - own, own, best, arg
base = list(range(N)); I = [score(base, p) for p in range(N)]; tau = float(np.percentile([x[0] for x in I], 95))
rng = np.random.default_rng(0); hits = []
for _ in range(300):
    a = int(rng.integers(N)); far = [p for p in range(N) if abs(p - a) >= 15]; q = int(rng.choice(far))
    o = base[:a] + base[a + 1:]; o.insert(q if q < a else q - 1, a); hits.append(score(o, o.index(a))[0] > tau)
power = float(np.mean(hits))
cands = [dict(leaf=leaves[p], I=round(I[p][0], 4), own=round(I[p][1], 3), best=round(I[p][2], 3),
              near_leaves=[leaves[j] for j in range(max(0, I[p][3] - 5), min(N, I[p][3] + 6))]) for p in range(N) if I[p][0] > tau]
out = dict(n_leaves=N, tau=tau, power=power, label="candidates for misplacement" if power >= 0.5 else "outliers", flagged=cands)
print(f"{N} leaves; tau {tau:.4f}; planted power {power:.2f} -> {out['label']}")
for c in cands: print(f"  leaf {c['leaf']}: I {c['I']:+.3f} (own {c['own']}, best {c['best']}) resembles leaves {c['near_leaves'][0]}-{c['near_leaves'][-1]}")
json.dump(out, open(D / "out_misplaced_leaves.json", "w"), indent=1)
