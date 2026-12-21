"""Descriptive (Casey 2026-11-19: "What are the statistics of character apposition?"): how much of the combinatorial space each text uses.
N = 30,000 words each; alphabet = symbols with >= 20 occurrences. Within-word n-grams with word-boundary marks. -> data/out_combinatorics.json"""
import sys, json, pathlib, math
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
import multilang_stats as MS, glyph_inventory_entropy as GIE
N = 30000; texts = {"VMS own OCR (EVA letters)": MS.vms_words("own")[:N]}
texts["VMS own OCR (ch, sh, benches as units)"] = ["".join(chr(0x100 + i) if len(u) > 1 else u for u in [x for x in GIE.tok(w, GIE.UNITS["T1"])] for i in [hash(u) % 200]) for w in texts["VMS own OCR (EVA letters)"]]
for name, ws in MS.corpora(N).items():
    if name in ("Latin (Descartes+Pliny)", "Italian (Dante)", "Spanish (Quijote)", "German (Faust)", "English (KJV)", "Finnish (folk-poetry language) (fin)", "Hebrew (medieval, Rabbinic) (heb_med_pd)"): texts[name] = ws[:N]
out = {}
for name, ws in texts.items():
    c = Counter("".join(ws)); A = [g for g, n in c.items() if n >= 20]; a = len(A); S = set(A)
    ws2 = [w for w in ws if all(g in S for g in w)]
    bi = Counter((w[i], w[i + 1]) for w in ws2 for i in range(len(w) - 1)); tri = Counter(w[i:i + 3] for w in ws2 for i in range(len(w) - 2))
    bi5 = sum(v >= 5 for v in bi.values()); tri5 = sum(v >= 5 for v in tri.values())
    start = len({w[0] for w in ws2}); end = len({w[-1] for w in ws2})
    types = Counter(ws2); byL = Counter(len(w) for w in types); tokL = Counter(len(w) for w in ws2)
    r = dict(alphabet=a, bigram_types=len(bi), bigram_frac=len(bi) / a ** 2, bigram5_frac=bi5 / a ** 2, trigram_types=len(tri), trigram_frac=len(tri) / a ** 3, trigram5_frac=tri5 / a ** 3,
             word_types=len(types), types_len5=byL[5], frac_space_len5=byL[5] / a ** 5,
             top_letters_cover_90=next(k for k in range(1, a + 1) if sum(n for _, n in c.most_common(k)) >= 0.9 * sum(c.values())))
    out[name] = r
    print(f"{name:42s} A={a:2d}  bigrams used {r['bigram_frac']:.0%} (>=5x {r['bigram5_frac']:.0%})  trigrams used {r['trigram_frac']:.1%} (>=5x {r['trigram5_frac']:.1%})  "
          f"types {len(types):5d}  5-letter types {byL[5]:4d} = {r['frac_space_len5']:.1e} of {a}^5  letters for 90% of ink {r['top_letters_cover_90']}")
json.dump(out, open(R / "data/out_combinatorics.json", "w"), indent=1)
