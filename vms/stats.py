"""Core statistics: character entropies, word-length distribution, Zipf, TTR, for VMS and comparison texts."""
import math, re, unicodedata
from collections import Counter
import numpy as np

def strip_gutenberg(t):
    s = t.find("*** START"); e = t.find("*** END")
    if s >= 0: t = t[t.find("\n", s) + 1:e if e > 0 else None]
    return t

def normalize_text(t):
    t = unicodedata.normalize("NFKD", t.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = t.replace("j", "i").replace("v", "u") if False else t
    return re.findall(r"[a-zß]+", t)

def char_entropies(words, sep=" "):
    s = sep.join(words)
    c1 = Counter(s); n = sum(c1.values())
    h1 = -sum(v / n * math.log2(v / n) for v in c1.values())
    c2 = Counter(zip(s, s[1:])); n2 = sum(c2.values())
    H2 = -sum(v / n2 * math.log2(v / n2) for v in c2.values())
    c3 = Counter(zip(s, s[1:], s[2:])); n3 = sum(c3.values())
    H3 = -sum(v / n3 * math.log2(v / n3) for v in c3.values())
    return dict(h0=math.log2(len(c1)), h1=h1, h2=H2 - h1, h3=H3 - H2, alphabet=len(c1), chars=n)

def word_stats(words):
    c = Counter(words); N = len(words); V = len(c)
    freqs = np.array(sorted(c.values(), reverse=True), float); r = np.arange(1, V + 1)
    m = (r >= 5) & (r <= 1000)
    slope = np.polyfit(np.log(r[m]), np.log(freqs[m]), 1)[0]
    lens = Counter(len(w) for w in c)  # by type
    hapax = sum(1 for v in c.values() if v == 1)
    hw = -sum(v / N * math.log2(v / N) for v in c.values())
    return dict(tokens=N, types=V, ttr_first10k=len(set(words[:10000])) / 10000, hapax_frac=hapax / V,
                zipf_slope=slope, mean_len_tok=np.mean([len(w) for w in words]), word_entropy=hw,
                len_hist_types={k: lens[k] for k in sorted(lens)})
