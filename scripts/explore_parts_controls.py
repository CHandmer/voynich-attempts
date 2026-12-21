"""Exploratory controls for parts_inventory (advisor review 2026-11-21):
 (a) fused-word share with both parts >= 2 glyph units / letters;  (b) ZL transcription as a labelled external check;
 (c) VMS glyph-trigram gibberish through the same Morfessor run (is M = 640 just low h2?)."""
import sys, math, pathlib, json
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import multilang_stats as M, morfessor
from zodiac_variants import units
from decipher import gibberish
N = 34985; OUT = {}
def go(words, name):
    cnt = Counter(words); m = morfessor.BaselineModel()
    m.load_data([(c, w) for w, c in cnt.items()], count_modifier=lambda x: int(round(math.log(x + 1, 2))) or 1); m.train_batch()
    seg = {w: m.viterbi_segment(w)[0] for w in cnt}; mc = Counter(x for w, c in cnt.items() for x in seg[w] for _ in range(c))
    common = {w for w, c in cnt.items() if c >= 20}; big = Counter(zip(words[:-1], words[1:])); n = len(words); r = {}
    for mn in (1, 2):
        j = s = 0; e = 0.0
        for w, c in cnt.items():
            p = tuple(seg[w])
            if len(p) == 2 and all(x in common and len(x) >= mn for x in p): j += c; s += big[p]; e += cnt[p[0]] * cnt[p[1]] / n
        r[f"fused_share_min{mn}"] = j / n; r[f"split_ratio_min{mn}"] = s / max(e, 1e-9)
    r.update(M=len(mc), per=sum(len(seg[w]) * c for w, c in cnt.items()) / n, types=len(cnt))
    print(f"{name:28s} types {r['types']:5d} M {r['M']:5d} morphs/word {r['per']:.2f} | fused share (parts>=1) {r['fused_share_min1']:.3f} (parts>=2) {r['fused_share_min2']:.3f} | split/chance (>=2) {r['split_ratio_min2']:.2f}", flush=True)
    OUT[name] = r
for src in ("own", "zl"):
    V = [w for w in M.vms_words(src) if "?" not in w][:N]
    inv = sorted({u for w in V for u in units(w)}); enc = {u: chr(0x4e00 + i) for i, u in enumerate(inv)}
    VE = ["".join(enc[u] for u in units(w)) for w in V]
    go(VE, f"Voynich ({src})")
    if src == "own":
        for sd in (0, 1): go(["".join(g) for g in gibberish([tuple(w) for w in VE], seed=sd)], f"VMS trigram gibberish s{sd}")
C = M.corpora(10 ** 9)
for k in ["Latin (Descartes+Pliny)", "Italian (Dante)", "Old Czech (ces_old)", "German (Faust)"]: go([x for x in C[k] if x][:N], k[:28])
json.dump(OUT, open(R / "data/out_parts_controls.json", "w"), indent=1)
