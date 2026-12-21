"""Casey 2026-12-04: "extend the word map to all the words in the corpus". Same construction as the Voynich word map in word_structure.py
(our own reading, M.vms_words("own"); glyph units; a link for one-unit edit distance; same ending/beginning classes), but every word type.
Layout: Fruchterman-Reingold on the GPU (torch), seed 3, with weak gravity so isolated words stay on the canvas. -> site/data/wordmap_all.json"""
import sys, json, math, pathlib, collections, numpy as np, torch
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import multilang_stats as M
from zodiac_variants import units
V = M.vms_words("own"); cnt = collections.Counter(V); words = [w for w, _ in cnt.most_common()]; U = [units(w) for w in words]; n = len(words)
idx = {u: i for i, u in enumerate(U)}
# one-unit edits via deletion keys: substitution = same key after deleting position k; insertion/deletion = one word equals the other minus one unit
dk = collections.defaultdict(list)
for i, u in enumerate(U):
    for k in range(len(u)): dk[(k, u[:k] + u[k + 1:])].append(i)
E = set()
for (k, key), lst in dk.items():
    for a in range(len(lst)):
        for b in range(a + 1, len(lst)): E.add((min(lst[a], lst[b]), max(lst[a], lst[b])))   # substitution at k
    j = idx.get(key)
    if j is not None:
        for i in lst: E.add((min(i, j), max(i, j)))   # deletion of one unit
E = sorted(e for e in E if e[0] != e[1]); print("types", n, "tokens", len(V), "links", len(E), flush=True)
deg = np.zeros(n, int)
for a, b in E: deg[a] += 1; deg[b] += 1
# components
par = list(range(n))
def f(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for a, b in E: par[f(a)] = f(b)
comp = collections.Counter(f(i) for i in range(n)); giant_root = comp.most_common(1)[0][0]
giant = comp[giant_root]; isolated = int((deg == 0).sum()); islands = sum(1 for r, c in comp.items() if c > 1 and r != giant_root)
giant_tok = sum(cnt[words[i]] for i in range(n) if f(i) == giant_root) / len(V)
print("giant", giant, f"({giant/n:.1%} of types, {giant_tok:.1%} of tokens)", "isolated", isolated, "other islands", islands, flush=True)
# GPU Fruchterman-Reingold
dev = "cuda"; g = torch.Generator(device=dev).manual_seed(3)
P = torch.rand(n, 2, device=dev, generator=g) * 2 - 1; ei = torch.tensor(E, device=dev).T
k = 1.6 / math.sqrt(n); T = 0.1; iters = 600
for it in range(iters):
    d = P[:, None, :] - P[None, :, :]; dist = d.norm(dim=-1).clamp_min(1e-3)
    disp = (d * (k * k / dist ** 2)[..., None]).sum(1)                     # repulsion
    e = P[ei[0]] - P[ei[1]]; el = e.norm(dim=-1, keepdim=True).clamp_min(1e-3); fa = e * el / k
    disp.index_add_(0, ei[0], -fa); disp.index_add_(0, ei[1], fa)          # attraction along links
    disp -= P * 0.6 * P.norm(dim=-1, keepdim=True)                           # weak gravity keeps loners on the canvas
    ln = disp.norm(dim=-1, keepdim=True).clamp_min(1e-9); P += disp / ln * torch.minimum(ln, torch.tensor(T, device=dev))
    T = 0.1 * (1 - it / iters) + 0.002
xs = P.cpu().numpy(); xs = (xs - xs.min(0)) / np.ptp(xs, 0)
import word_structure_cls as WC
nodes = [[w, int(cnt[w]), round(float(x), 4), round(float(y), 4), WC.endcls(w), WC.precls(w)] for w, (x, y) in zip(words, xs)]
out = dict(n_tokens=len(V), n_types=n, cols=["w", "n", "x", "y", "end", "pre"], nodes=nodes, edges=[list(e) for e in E],
           giant=int(giant), giant_tok=round(giant_tok, 4), isolated=isolated, islands=int(islands), hapax=int(sum(1 for w in words if cnt[w] == 1)))
json.dump(out, open(R / "site/data/wordmap_all.json", "w"), separators=(",", ":"))
print("wrote", (R / "site/data/wordmap_all.json").stat().st_size // 1024, "KB", flush=True)
