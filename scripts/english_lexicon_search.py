"""Search for a restricted English lexicon with VMS-like next-letter statistics: for each letter choose <= K allowed successors (letters or
word end), <= K0 allowed word-initial letters; maximise the frequency-weighted count of English words whose every transition is allowed.
Simulated annealing. Word list /usr/share/dict/words; weights from English corpora (KJV + Middle/Early English genre texts).
-> data/english_lexicon.json"""
import re, json, math, random, pathlib, sys, numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts"))
import multilang_stats as MS
K, K0 = int(sys.argv[1]) if len(sys.argv) > 1 else 3, int(sys.argv[2]) if len(sys.argv) > 2 else 7
freq = Counter(MS.norm_words(MS.strip_gutenberg(open(D / "corpora/pg10.txt", encoding="utf-8", errors="ignore").read())))
for f in ("eng_plague.txt", "eng_simples.txt"):
    p = D / "corpora/genre" / f
    if p.exists(): freq.update(MS.norm_words(open(p, encoding="utf-8", errors="ignore").read()))
words = sorted({w for w in (l.strip() for l in open("/usr/share/dict/words")) if re.fullmatch(r"[a-z]{2,9}", w)})
A = "abcdefghijklmnopqrstuvwxyz"; S = "^" ; E = "$"; idx = {c: i for i, c in enumerate(A + S + E)}
def trans(w): s = S + w + E; return [idx[a] * 28 + idx[b] for a, b in zip(s, s[1:])]
wt = np.array([math.log(2 + freq[w]) * (1.0 if freq[w] else 0.15) for w in words])
M = np.zeros((len(words), 28 * 28), np.int8)
for i, w in enumerate(words): M[i, trans(w)] = 1
used = M.any(0)
def score(T):
    allowed = np.zeros(28 * 28, np.int8)
    for a, succ in T.items():
        for b in succ: allowed[idx[a] * 28 + idx[b]] = 1
    cov = (M @ (1 - allowed)) == 0; return float(wt[cov].sum()), cov
pair_w = (M * wt[:, None]).sum(0)          # frequency-weighted demand of each transition, for initialisation
rng = random.Random(0)
def options(a): return [b for b in (A + E if a != S else A)]
T = {a: sorted(options(a), key=lambda b: -pair_w[idx[a] * 28 + idx[b]])[: (K0 if a == S else K)] for a in A + S}
cur, _ = score(T); best = (cur, {k: list(v) for k, v in T.items()})
for step in range(6000):
    temp = 0.02 * max(cur, 50) * (1 - step / 6000) + 0.1; a = rng.choice(A + S); k = K0 if a == S else K
    new = [b for b in options(a) if b not in T[a]]; T2 = dict(T); s = list(T[a]); s[rng.randrange(len(s))] = rng.choice(new); T2[a] = s
    sc, _ = score(T2)
    if sc > cur or rng.random() < math.exp((sc - cur) / temp):
        T, cur = T2, sc
        if cur > best[0]: best = (cur, {k: list(v) for k, v in T.items()})
    if step % 1000 == 0: print(step, round(cur, 1), round(best[0], 1), flush=True)
sc, cov = score(best[1]); lex = sorted([w for w, c in zip(words, cov) if c], key=lambda w: -freq[w])
print("covered words:", int(cov.sum()), "| with corpus frequency > 0:", sum(freq[w] > 0 for w in lex))
print("successors:", {a: "".join(v) for a, v in best[1].items()})
print("top 300:", " ".join(lex[:300]))
json.dump(dict(K=K, K0=K0, successors=best[1], lexicon=lex, freq={w: freq[w] for w in lex}), open(D / f"english_lexicon_K{K}.json", "w"), indent=1)
