"""Descriptive: the same statistics for the VMS (from a chosen source) and every comparison corpus (old + medieval),
at an equal token count N (default 30,000 words; corpora with fewer words are flagged). Unicode-aware normalisation:
NFKD, strip combining marks (niqqud, harakat, accents), lowercase, keep letters only; words = maximal letter runs.
Usage: multilang_stats.py [--vms zl|own] -> data/out_multilang_<src>.json"""
import sys, json, pathlib, math, re, unicodedata, subprocess, argparse, random
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.stats import strip_gutenberg
from vowel_consonant import maxcut, adj
def norm_words(text):
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.findall(r"[^\W\d_]+", t)
def H(c):
    n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values())
def comp_bits(words):
    """gzip/bzip2 bits per letter and per word on the joined text (no train context; same for every corpus)"""
    s = " ".join(words).encode(); out = {}
    for name, cmd in (("gzip", ["gzip", "-9", "-c"]), ("bzip2", ["bzip2", "-9", "-c"])):
        b = len(subprocess.run(cmd, input=s, capture_output=True).stdout) * 8; out[name + "_per_letter"] = b / sum(map(len, words)); out[name + "_per_word"] = b / len(words)
    return out
def density(words, nt=1500):
    c = Counter(words); types = [w for w, n in c.most_common() if n >= 2][:nt]; S = set(types); al = set("".join(types)); hit = 0
    for w in types:
        f = any(w[:i] + w[i + 1:] in S for i in range(len(w))) if len(w) > 1 else False
        if not f:
            for i in range(len(w) + 1):
                for a in al:
                    if w[:i] + a + w[i:] in S or (i < len(w) and a != w[i] and w[:i] + a + w[i + 1:] in S): f = True; break
                if f: break
        hit += f
    return hit / max(1, len(types))
def stats(words):
    s = " ".join(words); c1 = Counter(s); c2 = Counter(zip(s, s[1:])); c3 = Counter(zip(s, s[1:], s[2:]))
    h1 = H(c1); h2 = H(c2) - h1; h3 = H(c3) - H(c2); cw = Counter(words); N = len(words)
    f = np.array(sorted(cw.values(), reverse=True), float); rk = np.arange(1, len(f) + 1); m = (rk >= 5) & (rk <= min(1000, len(f)))
    L = np.array([len(w) for w in words])
    syms = [g for g, n in Counter("".join(words)).most_common() if n >= 20]; ww = [w for w in words if all(g in set(syms) for g in w)]
    M = adj(ww, syms); np.fill_diagonal(M, 0); cut = maxcut(M, syms, 60)[0]
    rng = random.Random(0); sw = ["".join(rng.sample(w, len(w))) for w in ww]; Mn = adj(sw, syms); np.fill_diagonal(Mn, 0); cutn = maxcut(Mn, syms, 30)[0]
    r = dict(tokens=N, alphabet=len(syms), h1=h1, h2=h2, h3=h3, h2_over_h1=h2 / h1, wlen=float(L.mean()), wlen_sd=float(L.std()),
             short12=float((L <= 2).mean()), long9=float((L >= 9).mean()), types=len(cw), hapax=sum(v == 1 for v in cw.values()) / len(cw),
             zipf=float(np.polyfit(np.log(rk[m]), np.log(f[m]), 1)[0]), top1=float(f[0] / N), top10=float(f[:10].sum() / N),
             redup=sum(a == b for a, b in zip(words, words[1:])) / (N - 1), alternation_excess=float(cut - cutn), density=density(words))
    r.update(comp_bits(words)); return r
def corpora(N):
    C = {}
    old = (("Latin (Descartes+Pliny)", ["pg23306.txt", "pliny_norm.txt"]), ("Italian (Dante)", ["pg1012.txt"]), ("Spanish (Quijote)", ["pg2000.txt"]),
           ("German (Faust)", ["pg2229.txt"]), ("English (KJV)", ["pg10.txt"]))
    for name, fs in old:
        ws = []
        for f in fs: ws += norm_words(strip_gutenberg(open(D / "corpora" / f, encoding="utf-8", errors="ignore").read()))
        C[name] = ws
    for e in json.load(open(D / "corpora/medieval/manifest.json")):
        C[f"{e['language']} ({e['code']})"] = norm_words(open(D / "corpora/medieval" / f"{e['code']}.txt", encoding="utf-8").read())
    return C
def vms_words(src):
    if src == "zl":
        import word_order_test as W
        return [w for _, ls in W.vms_lines() for l in ls for w in l]
    d = json.load(open(D / "ocr/own_transcription.json"))
    return [w for sc in sorted(d) for _, t in d[sc] for w in t.split() if w and "?" not in w]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--vms", default="zl"); ap.add_argument("--N", type=int, default=30000); a = ap.parse_args()
    res = {}; V = vms_words(a.vms); res[f"VMS ({a.vms})"] = stats(V[:a.N]); res[f"VMS ({a.vms})"]["available"] = len(V)
    for name, ws in corpora(a.N).items():
        r = stats(ws[:a.N]); r["available"] = len(ws); r["short_corpus"] = len(ws) < a.N; res[name] = r
        print(f"{name:42s} n={min(len(ws), a.N):6d} h2 {r['h2']:.2f} h2/h1 {r['h2_over_h1']:.2f} wlen {r['wlen']:.2f}±{r['wlen_sd']:.2f} types {r['types']} zipf {r['zipf']:.2f} top1 {r['top1']:.3f} alt {r['alternation_excess']:+.2f} dens {r['density']:.2f} bz/letter {r['bzip2_per_letter']:.2f} bz/word {r['bzip2_per_word']:.1f}", flush=True)
    v = res[f"VMS ({a.vms})"]; print(f"{'VMS ('+a.vms+')':42s} n={v['tokens']:6d} h2 {v['h2']:.2f} h2/h1 {v['h2_over_h1']:.2f} wlen {v['wlen']:.2f}±{v['wlen_sd']:.2f} types {v['types']} zipf {v['zipf']:.2f} top1 {v['top1']:.3f} alt {v['alternation_excess']:+.2f} dens {v['density']:.2f} bz/letter {v['bzip2_per_letter']:.2f} bz/word {v['bzip2_per_word']:.1f}")
    json.dump(res, open(D / f"out_multilang_{a.vms}.json", "w"), indent=1)
