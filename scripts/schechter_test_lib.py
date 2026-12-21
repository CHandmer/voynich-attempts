"""Library part of schechter_test.py (LM + statistic). Test of the scott-schechter/voynich-decoded glossary (audit A10; registered NOTES 2026-12-02 before running). The glossary saw every
page, so no held-out pages exist; instead, does the glossed text have Latin WORD ORDER? Glossary parsed as text from tools/glossary-export.js
at commit 71f2f3c (never executed); lookup reimplemented from decode.js: direct, then with bench gallows cth/ckh/cph/cfh removed.
LM: Latin word bigrams (interpolated absolute discounting, d=0.75) trained on the Latin Bible. Statistic S = mean over adjacent glossed pairs
within a line (both words in LM vocabulary) of log2 P(b|a) - log2 P(b): how much the previous word helps, i.e. Latin word order.
Nulls: (1) 1,000 within-line shuffles of the VMS words (glossary fixed); (2) 200 glossaries with glosses permuted among EVA words of
similar VMS frequency (bands of 50 by rank): equally flexible, same unigram fit. Validity: the Latin herbal (not in the LM) must beat 99% of
its own within-line shuffles. Rule: the glossary shows Latin word order only if S_VMS > 99th percentile of BOTH nulls. -> out_schechter_test.json"""
import sys, re, json, math, random, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts"), str(R)]
from vms.ivtff import parse
S_DIR = pathlib.Path("data/schechter_71f2f3c")
txt = open(S_DIR / "glossary-export.js", encoding="utf-8").read(); GLOSS = json.loads(txt[txt.index("{"):txt.rindex("}") + 1])
GAL = re.compile("cth|ckh|cph|cfh")
def look(w, G):
    if w in G: return G[w]
    s = GAL.sub("", w); return G.get(s) if s != w else None
bible = [l.split() for l in open(R / "data/corpora/bible_latin_lines.txt")] if (R / "data/corpora/bible_latin_lines.txt").exists() else None
if bible is None:
    from ivtff_parser import load_comparison_corpora
    toks = load_comparison_corpora(min_tokens=20000)["bible:Latin"][1]; bible = [toks[i:i + 12] for i in range(0, len(toks), 12)]
uni = Counter(w for l in bible for w in l); big = defaultdict(Counter)
for l in bible:
    for a, b in zip(l, l[1:]): big[a][b] += 1
N = sum(uni.values()); V = len(uni); d = 0.75
def lp_uni(b): return math.log2((uni[b] + 0.5) / (N + 0.5 * V))
def lp_big(a, b):
    c = big[a]; n = sum(c.values()); pu = (uni[b] + 0.5) / (N + 0.5 * V)
    if not n: return math.log2(pu)
    return math.log2(max(c[b] - d, 0) / n + d * len(c) / n * pu)
def S(lines):
    g = [x - y for l in lines for a, b in zip(l, l[1:]) if a and b and a in uni and b in uni for x, y in [(lp_big(a, b), lp_uni(b))]]
    return float(np.mean(g)) if g else float("nan"), len(g)
