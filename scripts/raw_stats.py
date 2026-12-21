"""Descriptive: raw text statistics of the VMS vs five languages at equal token count, and the effect of simple
inverse transforms on the VMS. -> data/out_raw_stats.json"""
import sys, json, pathlib, math
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import word_order_test as W
def H(c):
    n = sum(c.values()); return -sum(v / n * math.log2(v / n) for v in c.values())
def stats(words, label=""):
    s = " ".join(words); c1 = Counter(s); c2 = Counter(zip(s, s[1:])); c3 = Counter(zip(s, s[1:], s[2:]))
    h1 = H(c1); h2 = H(c2) - h1; h3 = H(c3) - H(c2)
    cw = Counter(words); N = len(words); f = np.array(sorted(cw.values(), reverse=True), float); rk = np.arange(1, len(f) + 1)
    m = (rk >= 5) & (rk <= min(1000, len(f)))
    zipf = float(np.polyfit(np.log(rk[m]), np.log(f[m]), 1)[0])
    L = np.array([len(w) for w in words])
    # within-word glyph-position entropy: H(glyph | position from start), averaged
    return dict(alphabet=sum(1 for k, v in c1.items() if v >= 5 and k != " "), h1=h1, h2=h2, h3=h3, wlen=float(L.mean()), wlen_sd=float(L.std()),
                types=len(cw), hapax=sum(1 for v in cw.values() if v == 1) / len(cw), zipf=zipf, top10=float(f[:10].sum() / N),
                Hword=H(cw), redup=sum(a == b for a, b in zip(words, words[1:])) / (N - 1), tokens=N)
def vmsw(lang=None): return [w for _, ls in W.vms_lines(lang) for l in ls for w in l]
def langw(files, N):
    ws = [w for _, ls in W.lang_lines(files, 10 ** 9) for l in ls for w in l]; return ws[:N]
# ---- inverse transforms on VMS words ----
UNITS = ["cth", "ckh", "cph", "cfh", "ch", "sh", "iiin", "iin", "in", "iir", "ir", "eee", "ee", "qo"]
def merge_units(w):
    out, i, sym = [], 0, {u: chr(0x100 + k) for k, u in enumerate(UNITS)}
    while i < len(w):
        for u in UNITS:
            if w.startswith(u, i): out.append(sym[u]); i += len(u); break
        else: out.append(w[i]); i += 1
    return "".join(out)
def bpe(words, n):
    """n within-word pair merges (most frequent first): the inverse of a verbose cipher that spells one plaintext letter with 2+ glyphs"""
    seqs = [list(w) for w in words]; nxt = 0x400
    for _ in range(n):
        c = Counter(p for s in seqs for p in zip(s, s[1:]))
        if not c: break
        (a, b), _ = c.most_common(1)[0]; new = chr(nxt); nxt += 1
        for s in seqs:
            i = 0
            while i < len(s) - 1:
                if s[i] == a and s[i + 1] == b: s[i:i + 2] = [new]
                i += 1
    return ["".join(s) for s in seqs]
PREF = ["qo", "q", "o", "y", "d", "s", "ch", "sh"]; SUFF = ["aiin", "ain", "iin", "dy", "y", "ol", "al", "or", "ar", "l", "r", "s", "m", "n"]
def strip_affixes(w, pre=True, suf=True):
    if pre:
        for p in PREF:
            if w.startswith(p) and len(w) > len(p) + 1: w = w[len(p):]; break
    if suf:
        for s in SUFF:
            if w.endswith(s) and len(w) > len(s) + 1: w = w[:-len(s)]; break
    return w
def split_affixes(words):
    out = []
    for w in words:
        p = next((x for x in PREF if w.startswith(x) and len(w) > len(x) + 1), "")
        r = w[len(p):]; s = next((x for x in SUFF if r.endswith(x) and len(r) > len(x) + 1), "")
        out += [x for x in (p, r[:len(r) - len(s)] if s else r, s) if x]
    return out
def join_pairs(words): return [a + b for a, b in zip(words[0::2], words[1::2])]
if __name__ == "__main__":
    V = vmsw(); N = len(V); res = {}
    res["VMS"] = stats(V); res["VMS A"] = stats(vmsw("A")); res["VMS B"] = stats(vmsw("B"))
    for name, fs in (("Latin", ["pg23306.txt", "pliny_norm.txt"]), ("Italian", ["pg1012.txt"]), ("Spanish", ["pg2000.txt"]),
                     ("German", ["pg2229.txt"]), ("English", ["pg10.txt"])):
        res[name] = stats(langw(fs, N))
    T = {"merge EVA units (ch, sh, qo, iin...)": [merge_units(w) for w in V]}
    for n in (10, 20, 40, 80): T[f"BPE {n} merges"] = bpe(V, n)
    T["strip prefix"] = [strip_affixes(w, True, False) for w in V]; T["strip suffix"] = [strip_affixes(w, False, True) for w in V]
    T["strip both"] = [strip_affixes(w) for w in V]
    T["split prefix|stem|suffix into words"] = split_affixes(V)
    T["join word pairs"] = join_pairs(V)
    T["merge units + join pairs"] = join_pairs([merge_units(w) for w in V])
    for k, ws in T.items(): res["T: " + k] = stats(ws)
    json.dump(res, open(R / "data/out_raw_stats.json", "w"), indent=1)
    keys = ["alphabet", "h1", "h2", "h3", "wlen", "types", "hapax", "zipf", "top10", "Hword", "redup", "tokens"]
    print(f"{'':42s}" + "".join(f"{k:>8s}" for k in keys))
    for n, r in res.items(): print(f"{n[:42]:42s}" + "".join(f"{r[k]:8.3f}" if isinstance(r[k], float) else f"{r[k]:8d}" for k in keys))
