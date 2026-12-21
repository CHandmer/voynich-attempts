"""Casey (2026-11-19): write an English passage with VMS-like next-character statistics. Helpers: statistics of a passage, and the same on random
equal-length samples of the VMS (own OCR) and of English (KJV, Faust-translation-free English prose) as targets. -> data/out_english_vms_style.json"""
import sys, json, math, random, pathlib, re
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
def stats(words):
    s = " ".join(words) + " "; c1 = Counter(s); c2 = Counter(zip(s, s[1:])); n1 = sum(c1.values()); n2 = sum(c2.values())
    H1 = -sum(v / n1 * math.log2(v / n1) for v in c1.values()); H2 = -sum(v / n2 * math.log2(v / n2) for v in c2.values())
    nxt = defaultdict(Counter)
    for a, b in zip(s, s[1:]): nxt[a][b] += 1
    k90 = top = 0
    for a, c in nxt.items():
        t = sum(c.values()); cum = 0; top += c.most_common(1)[0][1] / n2
        for i, (_, v) in enumerate(c.most_common()):
            cum += v
            if cum >= 0.9 * t: k90 += t / n2 * (i + 1); break
    L = [len(w) for w in words]; m = sum(L) / len(L)
    return dict(words=len(words), h1=H1, h2=H2 - H1, succ90=k90, top_next=top, wlen=m, wlen_sd=(sum((x - m) ** 2 for x in L) / len(L)) ** 0.5, types=len(set(words)))
def sample_stats(ws, n, reps=200, seed=0):
    rng = random.Random(seed); S = [stats(ws[i:i + n]) for i in (rng.randrange(len(ws) - n) for _ in range(reps))]
    return {k: (sum(s[k] for s in S) / reps, (sum((s[k] - sum(t[k] for t in S) / reps) ** 2 for s in S) / reps) ** 0.5) for k in S[0]}
if __name__ == "__main__":
    import multilang_stats as MS
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    V = MS.vms_words("own"); C = MS.corpora(30000)
    out = {"VMS": sample_stats(V, n), "English KJV": sample_stats(C["English (KJV)"], n), "Latin": sample_stats(C["Latin (Descartes+Pliny)"], n)}
    for k, v in out.items(): print(k, {a: f"{m:.2f}±{s:.2f}" for a, (m, s) in v.items() if a != "words"})
    json.dump(out, open(R / "data/out_english_vms_style_targets.json", "w"), indent=1)
