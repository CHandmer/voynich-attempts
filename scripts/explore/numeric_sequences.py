"""Exploratory 2026-12-04 (Casey: "Go looking for other potential numeric sequences").
(1) shared ordered sign n-grams between the non-word sign lists vs within-list shuffle;
(2) zodiac label rings: best-rotation position alignment between signs vs shuffled labels."""
import sys, random, itertools, collections, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "scripts"), str(R)]
import word_order_test as W
S = {'f49v col': "f o r y e @140 k s p o @192 y e @140 @164 p o @192 y e @140 d y e k y",
     'f57v r3 unit': "o l d r v x k m f @169 v t r @170 @171 y c @172",
     'f57v r5': "o v l r m aiin d @170 c f s y l k x l r @171 ar o r a t l s d y",
     'f66r col': "y o s sh y d o f @169 x air d sh y f f y o d s f c @172 x t o @195 l r t o x p d",
     'f69r centre': "y d o l s e", 'fRos 94': "o r a r", 'f102v2': "o l o r o l"}
S = {k: v.split() for k, v in S.items()}
grams = lambda s, n: {tuple(s[i:i + n]) for i in range(len(s) - n + 1)}
def shared(S, n):
    out = collections.defaultdict(set)
    for a, b in itertools.combinations(S, 2):
        for g in grams(S[a], n) & grams(S[b], n): out[g] |= {a, b}
    return out
rng = random.Random(0)
for n in (2, 3):
    obs = len(shared(S, n)); null = [len(shared({k: rng.sample(v, len(v)) for k, v in S.items()}, n)) for _ in range(5000)]
    print(f"(1) n={n} shared {obs} null mean {np.mean(null):.2f} p {(1 + sum(x >= obs for x in null)) / 5001:.3f}", {' '.join(g): sorted(v) for g, v in shared(S, n).items()} if n == 3 else "")
Z = ["f70v2", "f70v1", "f71r", "f71v", "f72r1", "f72r2", "f72r3", "f72v3", "f72v2", "f72v1", "f73r", "f73v"]
L = {p: [] for p in Z}
for l in W.parse(R / 'data/raw/ZL3b-n.txt'):
    if l.page in Z and l.ltype.startswith('L'): L[l.page].append('.'.join(l.words))
SG = {'Pisces': L['f70v2'], 'Aries': L['f70v1'] + L['f71r'], 'Taurus': L['f71v'] + L['f72r1'], 'Gemini': L['f72r2'], 'Cancer': L['f72r3'],
      'Leo': L['f72v3'], 'Virgo': L['f72v2'], 'Libra': L['f72v1'], 'Scorpio': L['f73r'], 'Sagitt': L['f73v']}
bg = lambda s: {s[i:i + 2] for i in range(len(s) - 1)}
sim = lambda a, b: len(bg(a) & bg(b)) / max(1, len(bg(a) | bg(b)))
def best(a, b):
    M = np.array([[sim(x, y) for y in b] for x in a]); n = min(len(a), len(b))
    return max(np.mean([M[i, (i + s) % len(b)] for i in range(n)]) for s in range(len(b)))
rng = random.Random(0); ps = []
for a, b in itertools.combinations(SG, 2):
    o = best(SG[a], SG[b]); ps.append((1 + sum(best(SG[a], rng.sample(SG[b], len(SG[b]))) >= o for _ in range(200))) / 201)
ps = np.array(ps); print(f"(2) sign pairs {len(ps)}, p<0.05: {(ps < 0.05).sum()} (expected {0.05 * len(ps):.1f}), min p {ps.min():.3f}, median {np.median(ps):.2f}")
