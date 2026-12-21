"""Check an English passage against a restricted-successor lexicon (data/english_lexicon_K<k>.json) and report VMS-style statistics vs the
400-word-sample targets. Usage: check_passage.py <passage.txt> [K]"""
import sys, json, re, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
from english_vms_style import stats
txt = open(sys.argv[1]).read(); K = sys.argv[2] if len(sys.argv) > 2 else "5"
L = json.load(open(R / f"data/english_lexicon_K{K}.json")); T = {a: set(v) for a, v in L["successors"].items()}
ws = re.findall(r"[a-z]+", txt.lower()); bad = []
for w in ws:
    s = "^" + w + "$"; v = [a + b for a, b in zip(s, s[1:]) if b not in T.get(a, set())]
    if v: bad.append((w, v))
st = stats(ws); tg = json.load(open(R / "data/out_english_vms_style_targets.json"))
print("violations:", len(bad), sorted(set(w for w, _ in bad))[:60])
for k in ("h1", "h2", "succ90", "top_next", "wlen", "wlen_sd", "types"):
    print(f"  {k:9s} passage {st[k]:7.2f}   VMS {tg['VMS'][k][0]:7.2f} ± {tg['VMS'][k][1]:.2f}   English {tg['English KJV'][k][0]:7.2f}")
print("words", st["words"])
