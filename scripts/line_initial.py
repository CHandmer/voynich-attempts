"""Pre-registered (NOTES 2026-11-23): describe Voynich line-initial words; H1 extra-initial-glyph, H2 first-glyph share of position information. -> data/out_line_initial.json"""
import sys, json, math, random, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = ["-gemini/collab/gemini", str(R / "scripts")]
from ivtff_parser import RAW_DIR, parse_ivtff
def mi(pairs):
    n = len(pairs); cx = collections.Counter(a for a, _ in pairs); cy = collections.Counter(b for _, b in pairs); cxy = collections.Counter(pairs)
    return sum(c / n * math.log2(c * n / (cx[a] * cy[b])) for (a, b), c in cxy.items())
def corrected(pairs, k=20):
    rng = random.Random(0); lab = [a for a, _ in pairs]; ys = [b for _, b in pairs]; nul = []
    for _ in range(k): rng.shuffle(lab); nul.append(mi(list(zip(lab, ys))))
    return mi(pairs) - float(np.mean(nul))
def analyse(folios):
    first, inter, last, pfirst = [], [], [], []
    for f in folios:
        for l in f.loci:
            if l.locus_type != "P" or len(l.words) < 3: continue
            (pfirst if l.is_para_start else first).append(l.words[0]); inter += l.words[1:-1]; last.append(l.words[-1])
    ic = collections.Counter(inter); voc = {w for w, c in ic.items() if c >= 5}
    strip = lambda ws: float(np.mean([w[1:] in voc for w in ws if len(w) > 1]))
    def glyph_enrich(ws, pos):
        g = collections.Counter(w[pos] for w in ws); gi = collections.Counter(w[pos] for w in inter); n, ni = len(ws), len(inter)
        return sorted(((k, round(g[k] / n, 3), round(gi[k] / ni, 3), round((g[k] / n) / (gi[k] / ni + 1e-9), 2)) for k in set(g) | set(gi) if g[k] + gi[k] >= 30), key=lambda t: -t[3])
    fc = collections.Counter(first)
    enr = sorted(((w, c, ic[w], round((c / len(first)) / ((ic[w] + 0.5) / len(inter)), 1)) for w, c in fc.items() if c >= 8), key=lambda t: -t[3])[:15]
    pos = [("F", w) for w in first] + [("I", w) for w in inter]
    return dict(n_first=len(first), n_inter=len(inter), n_last=len(last),
                len_first=float(np.mean(list(map(len, first)))), len_inter=float(np.mean(list(map(len, inter)))), len_last=float(np.mean(list(map(len, last)))),
                len_parafirst=float(np.mean(list(map(len, pfirst)))) if pfirst else None,
                first_glyph=glyph_enrich(first, 0)[:8], first_glyph_depleted=glyph_enrich(first, 0)[-5:], last_glyph_of_last=glyph_enrich(last, -1)[:6],
                top_first_words=enr, strip_first=strip(first), strip_inter=strip(inter), H1_diff=strip(first) - strip(inter),
                mi_word=corrected(pos), mi_glyph1=corrected([(a, w[0]) for a, w in pos]), mi_rest=corrected([(a, w[1:]) for a, w in pos]))
if __name__ == "__main__":
    ZL = [f for f in parse_ivtff(RAW_DIR / "ZL3b-n.txt") if f.paragraph_words()]
    sets = {"all": ZL, "A": [f for f in ZL if f.language == "A"], "B": [f for f in ZL if f.language == "B"], "even": ZL[0::2], "odd": ZL[1::2]}
    out = {k: analyse(v) for k, v in sets.items()}
    for k, r in out.items():
        print(f"\n== {k}: first {r['n_first']} inter {r['n_inter']} | len first {r['len_first']:.2f} inter {r['len_inter']:.2f} last {r['len_last']:.2f} parafirst {r['len_parafirst']}")
        print("  first glyph enriched (g, share first, share inter, ratio):", r["first_glyph"][:6]); print("  depleted:", r["first_glyph_depleted"])
        print("  last glyph of last word enriched:", r["last_glyph_of_last"][:5]); print("  top first words (w, n first, n inter, ratio):", r["top_first_words"][:10])
        print(f"  H1 strip-first in vocab {r['strip_first']:.3f} vs interior {r['strip_inter']:.3f} diff {r['H1_diff']:+.3f}")
        print(f"  MI pos~word {r['mi_word']:.4f}  pos~glyph1 {r['mi_glyph1']:.4f} ({r['mi_glyph1']/r['mi_word']:.0%})  pos~rest {r['mi_rest']:.4f}")
    out["H1_holds"] = all(out[k]["H1_diff"] > 0.05 for k in ("A", "B", "even", "odd")); out["H2_holds"] = all(out[k]["mi_glyph1"] >= 0.5 * out[k]["mi_word"] for k in ("A", "B", "even", "odd"))
    print("\nH1", out["H1_holds"], "H2", out["H2_holds"]); json.dump(out, open(R / "data/out_line_initial.json", "w"), indent=1)
