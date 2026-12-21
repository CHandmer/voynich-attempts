"""Descriptive: glyph frequency, word frequency, word length, sentence/line length, paragraph length, and information per
word, for the VMS (paragraph text only, <%> paragraph starts) and comparison corpora. -> data/out_basic_stats.json"""
import sys, json, pathlib, re, math
import numpy as np
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.ivtff import parse
from vms.stats import strip_gutenberg, normalize_text
def dist(x):
    x = np.array(x, float); return dict(mean=float(x.mean()), sd=float(x.std()), median=float(np.median(x)), p10=float(np.percentile(x, 10)), p90=float(np.percentile(x, 90)), n=len(x))
def summary(words, units, paras, kind):
    c = Counter(words); N = len(words); g = Counter("".join(words)); G = sum(g.values())
    L = [len(w) for w in words]
    return dict(tokens=N, types=len(c), glyph_top=[(k, round(v / G, 4)) for k, v in g.most_common(12)], n_glyphs=len(g),
                glyph_top5_share=sum(v for _, v in g.most_common(5)) / G,
                word_top=[(k, round(v / N, 4)) for k, v in c.most_common(12)],
                wlen=dist(L), wlen_hist={k: round(v / N, 4) for k, v in sorted(Counter(min(x, 12) for x in L).items())},
                unit_kind=kind, unit_words=dist(units), para_words=dist(paras))
def vms(lang=None):
    words, lines, paras, cur = [], [], [], 0
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or (lang and l.props.get("L") != lang): continue
        ws = [w for w in l.words if "?" not in w and "*" not in w]
        if l.para_start and cur: paras.append(cur); cur = 0
        if ws: words += ws; lines.append(len(ws)); cur += len(ws)
    if cur: paras.append(cur)
    return summary(words, lines, paras, "line")
def lang(files, N):
    words, sents, paras = [], [], []
    for f in files:
        t = strip_gutenberg(open(R / "data/corpora" / f, encoding="utf-8", errors="ignore").read()).replace("\r", "")
        for p in re.split(r"\n\s*\n", t):
            pw = 0
            for s in re.split(r"[.!?;:]+", p):
                ws = [re.sub(r"[^a-z]", "", w.replace("ß", "ss")) for w in normalize_text(s)]; ws = [w for w in ws if w]
                if ws: words += ws; sents.append(len(ws)); pw += len(ws)
            if pw: paras.append(pw)
            if len(words) >= N: break
        if len(words) >= N: break
    return summary(words[:N], sents, paras, "sentence")
if __name__ == "__main__":
    res = {"VMS": vms(), "VMS A": vms("A"), "VMS B": vms("B")}; N = res["VMS"]["tokens"]
    for name, fs in (("Latin", ["pg23306.txt", "pliny_norm.txt"]), ("Italian (Dante, verse)", ["pg1012.txt"]), ("Spanish", ["pg2000.txt"]),
                     ("German (Faust, verse)", ["pg2229.txt"]), ("English (KJV)", ["pg10.txt"])):
        res[name] = lang(fs, N)
    json.dump(res, open(R / "data/out_basic_stats.json", "w"), indent=1)
    for k, r in res.items():
        print(f"== {k}: {r['tokens']} tokens, {r['types']} types, {r['n_glyphs']} symbols; top-5 symbols cover {r['glyph_top5_share']:.0%}")
        print("   symbols:", " ".join(f"{a}:{b:.3f}" for a, b in r["glyph_top"][:10]))
        print("   words:  ", " ".join(f"{a}:{b:.3f}" for a, b in r["word_top"][:8]))
        print(f"   word length mean {r['wlen']['mean']:.2f} sd {r['wlen']['sd']:.2f} | {r['unit_kind']} length (words) mean {r['unit_words']['mean']:.1f} median {r['unit_words']['median']:.0f} p10-p90 {r['unit_words']['p10']:.0f}-{r['unit_words']['p90']:.0f} | paragraph (words) mean {r['para_words']['mean']:.1f} median {r['para_words']['median']:.0f} n={r['para_words']['n']}")
        print("   wlen hist:", r["wlen_hist"])
