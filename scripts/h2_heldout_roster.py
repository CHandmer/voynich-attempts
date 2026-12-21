"""Post-hoc (2026-11-22), prompted by GPT's tokenized-Japanese reversal: re-score next-glyph predictability on every Bible XML with held-out
cross-entropy (bigram trained on even 500-pair blocks, scored on odd blocks, add-0.5 over the observed inventory). Unlike the plug-in
estimate, it cannot be biased low by sparse counts in large inventories. -> data/out_h2_heldout_roster.json"""
import sys, json, glob, pathlib, collections, math
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import bible_families as BF
from genre_wordorder import OWN
N = 200000
def pairs(ws, space):
    if space: s = " ".join(ws); return list(zip(s, s[1:]))[:N]
    return [(w[i], w[i + 1]) for w in ws for i in range(len(w) - 1)][:N]
def plug(P):
    c2 = collections.Counter(P); c1 = collections.Counter(a for a, _ in P); n = len(P)
    return -sum(v / n * math.log2(v / c1[a]) for (a, b), v in c2.items())
def xent(P, k=0.5):
    B = [P[i:i + 500] for i in range(0, len(P), 500)]; tr = [p for i, b in enumerate(B) if i % 2 == 0 for p in b]; te = [p for i, b in enumerate(B) if i % 2 for p in b]
    V = len({x for p in P for x in p}); c2 = collections.Counter(tr); c1 = collections.Counter(a for a, _ in tr)
    return -sum(math.log2((c2[(a, b)] + k) / (c1[a] + k * V)) for a, b in te) / len(te)
def score(ws):
    r = dict(words=len(ws), inventory=len({c for w in ws for c in w}))
    for sp in (False, True):
        P = pairs(ws, sp); t = "space" if sp else "within"; r[f"{t}_pairs"] = len(P)
        if len(P) < 20000: r[f"{t}_plugin"] = r[f"{t}_xent"] = float("nan"); continue
        r[f"{t}_plugin"] = plug(P); r[f"{t}_xent"] = xent(P)
    return r
out = {"VMS own OCR": score([w for v in OWN.values() for l in v for w in l])}
for f in sorted(glob.glob(str(BF.RAW / "*.xml"))):
    lang = pathlib.Path(f).stem
    try: ws = BF.words(lang, "\n".join(BF.verses(f)))
    except Exception as e: print(lang, "skip", e); continue
    if len(ws) < 20000: print(lang, "skip: short"); continue
    out[lang] = score(ws)
json.dump(out, open(R / "data/out_h2_heldout_roster.json", "w"), indent=1)
v = out["VMS own OCR"]
for t in ("within", "space"):
    rk = sorted([x for x in out.items() if x[1][f"{t}_xent"] == x[1][f"{t}_xent"]], key=lambda x: x[1][f"{t}_xent"])
    print(f"\n{t}: VMS held-out {v[t + '_xent']:.3f}; rank {[k for k, _ in rk].index('VMS own OCR') + 1} of {len(rk)}; lowest others:")
    for k, r in [x for x in rk if x[0] != "VMS own OCR"][:6]: print(f"   {k:28s} inv {r['inventory']:5d} held-out {r[t + '_xent']:.3f} plug-in {r[t + '_plugin']:.3f}")
    big = [(k, r[t + "_xent"] - r[t + "_plugin"]) for k, r in rk if r[t + "_xent"] - r[t + "_plugin"] > 0.2]
    print(f"   entries whose plug-in is > 0.2 bits below held-out: {len(big)}", sorted(big, key=lambda x: -x[1])[:8])
