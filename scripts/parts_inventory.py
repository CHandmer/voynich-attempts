"""Pre-registered 2026-11-21 (NOTES): data-driven parts inventory via Morfessor Baseline (MDL). -> data/out_parts_inventory.json"""
import sys, json, math, pathlib, numpy as np
from collections import Counter, defaultdict
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R / "scripts")); sys.path.insert(0, str(R))
import morfessor
import multilang_stats as M
from zodiac_variants import units
N = 34985
def run(words, name, decode=None):
    cnt = Counter(words)
    io = morfessor.MorfessorIO(); m = morfessor.BaselineModel()
    m.load_data([(c, w) for w, c in cnt.items()], count_modifier=lambda x: int(round(math.log(x + 1, 2))) or 1)
    m.train_batch()
    seg = {w: m.viterbi_segment(w)[0] for w in cnt}
    toks = [(seg[w], cnt[w]) for w in cnt]
    mc = Counter(); pos = defaultdict(Counter); per = 0
    for s, c in toks:
        per += len(s) * c
        for i, x in enumerate(s):
            p = "only" if len(s) == 1 else "first" if i == 0 else "last" if i == len(s) - 1 else "middle"
            mc[x] += c; pos[x][p] += c
    tot = sum(mc.values()); v = np.array(sorted(mc.values(), reverse=True)); cov90 = int(np.searchsorted(np.cumsum(v) / tot, 0.9)) + 1
    rigid = sum(max(pos[x].values()) for x in mc if max(pos[x].values()) >= 0.9 * mc[x]) / tot
    slots = Counter(pos[x].most_common(1)[0][0] for x in mc)
    dec = decode or (lambda x: x)
    top = {p: [(dec(x), mc[x]) for x, _ in sorted(((x, mc[x]) for x in mc if pos[x].most_common(1)[0][0] == p), key=lambda t: -t[1])[:25]] for p in ("first", "middle", "last", "only")}
    out = dict(M=len(mc), morphs_per_token=per / sum(cnt.values()), cover90=cov90, rigidity=rigid, slots=dict(slots), top=top, types=len(cnt))
    print(f"{name:32s} types {len(cnt):5d}  morphs {len(mc):5d}  per word {out['morphs_per_token']:.2f}  cover90 {cov90:5d}  rigidity {rigid:.2f}  slots {dict(slots)}", flush=True)
    return out, seg, cnt
if __name__ == "__main__":
    OUT = {}
    # VMS: glyph units -> single code points
    V = [w for w in M.vms_words("own") if "?" not in w][:N]
    inv = sorted({u for w in V for u in units(w)}); enc = {u: chr(0x4e00 + i) for i, u in enumerate(inv)}; de = {v: k for k, v in enc.items()}
    decode = lambda x: "".join(de[c] for c in x)
    VE = ["".join(enc[u] for u in units(w)) for w in V]
    o, seg, cnt = run(VE, "Voynich (own OCR)", decode); OUT["Voynich"] = o
    # P5: long words as compounds of common whole words
    common = {w for w, c in cnt.items() if c >= 20}; long_ = [(seg[w], c) for w, c in cnt.items() if len(seg[w]) >= 3]
    sh = sum(c * sum(x in common for x in s) for s, c in long_) / max(1, sum(c * len(s) for s, c in long_))
    OUT["Voynich"]["long_word_share_morphs_are_common_words"] = sh; OUT["Voynich"]["long_word_tokens"] = sum(c for _, c in long_)
    print(f"  VMS words of >= 3 morphs: {OUT['Voynich']['long_word_tokens']} tokens; share of their morphs that are common whole words: {sh:.2f}")
    OUT["Voynich"]["examples"] = [[decode(w), [decode(x) for x in seg[w]], cnt[w]] for w, _ in cnt.most_common(60)]
    C = M.corpora(10 ** 9)
    for k in ["Latin (Descartes+Pliny)", "Medieval Latin (herbal / natural-history register) (lat_med_herbal)", "Italian (Dante)", "German (Faust)",
              "Old Czech (ces_old)", "Finnish (folk-poetry language) (fin)", "Classical Arabic (ara_cla)"]:
        w = [x for x in C[k] if x][:N]
        o, seg2, cnt2 = run(w, k[:32]); OUT[k] = o
        common2 = {x for x, c in cnt2.items() if c >= 20}; l2 = [(seg2[x], c) for x, c in cnt2.items() if len(seg2[x]) >= 3]
        OUT[k]["long_word_share_morphs_are_common_words"] = sum(c * sum(m in common2 for m in s) for s, c in l2) / max(1, sum(c * len(s) for s, c in l2))
    json.dump(OUT, open(D / "out_parts_inventory.json", "w"), indent=1, ensure_ascii=False)
    v = OUT["Voynich"]; L = {k: o for k, o in OUT.items() if k != "Voynich"}
    print("P1 morphs/word > Latin, Italian, German:", all(v["morphs_per_token"] > L[k]["morphs_per_token"] for k in L if k.startswith(("Latin (D", "Italian", "German"))))
    print("P2 rigidity > all:", all(v["rigidity"] > o["rigidity"] for o in L.values()))
    print("P3 M < all:", all(v["M"] < o["M"] for o in L.values()))
