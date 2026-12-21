"""Is the low h2 an artefact of EVA's glyph segmentation? Recompute entropies under progressively coarser inventories.
T0 raw EVA; T1 benches/pedestals as units (ch sh cth ckh cph cfh); T2 + i-runs with final (in iin iiin ir iir) and ee/eee;
T3 + qo, dy, ai/aii runs merged (aggressive 'verbose cipher' reading). Writes data/out_glyph_entropy.json"""
import sys, json, pathlib, re, math
from collections import Counter
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from vms.ivtff import parse, words
from vms.stats import char_entropies
UNITS = {
 "T1": ["cth", "ckh", "cph", "cfh", "ch", "sh"],
 "T2": ["cth", "ckh", "cph", "cfh", "ch", "sh", "iiin", "iin", "in", "iir", "ir", "eee", "ee"],
 "T3": ["cth", "ckh", "cph", "cfh", "ch", "sh", "aiiin", "aiin", "ain", "aiir", "air", "iiin", "iin", "in", "iir", "ir", "eee", "ee", "qo", "dy"],
}
def tok(w, units):
    out, i = [], 0
    while i < len(w):
        for u in units:
            if w.startswith(u, i): out.append(u); i += len(u); break
        else: out.append(w[i]); i += 1
    return out
def ent(seqs):
    # seqs: list of token lists; join with space token
    s = []
    for t in seqs: s += t + [" "]
    c1 = Counter(s); n = len(s); h1 = -sum(v / n * math.log2(v / n) for v in c1.values())
    c2 = Counter(zip(s, s[1:])); n2 = sum(c2.values()); H2 = -sum(v / n2 * math.log2(v / n2) for v in c2.values())
    c3 = Counter(zip(s, s[1:], s[2:])); n3 = sum(c3.values()); H3 = -sum(v / n3 * math.log2(v / n3) for v in c3.values())
    return dict(alphabet=len(c1), symbols=n, h1=h1, h2=H2 - h1, h3=H3 - H2, mean_word_len=n / len(seqs) - 1)
L = parse(R / "data/raw/ZL3b-n.txt"); res = {}
for name, filt in [("all", None), ("A", lambda l: l.props.get("L") == "A"), ("B", lambda l: l.props.get("L") == "B")]:
    W = words(L, filt)
    res[name] = {"T0": ent([list(w) for w in W]), **{k: ent([tok(w, u) for w in W]) for k, u in UNITS.items()}}
# comparison languages under raw letters, cut to the VMS symbol count
B = json.load(open(R / "data/out_baseline_stats.json"))
for k, v in res["all"].items(): print(f"VMS all {k}: A={v['alphabet']:2d} h1={v['h1']:.2f} h2={v['h2']:.2f} h3={v['h3']:.2f} wlen={v['mean_word_len']:.2f}")
for k in ("A", "B"):
    print(k, " ".join(f"{t}:h2={v['h2']:.2f}" for t, v in res[k].items()))
print("languages h2:", {k: round(v["h2"], 2) for k, v in B.items() if not k.startswith("VMS")})
json.dump(res, open(R / "data/out_glyph_entropy.json", "w"), indent=1)
