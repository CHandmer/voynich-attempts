"""Descriptive (2026-12-09): adjacent same-word rate in every Bible translation (hyphens split, so Malay 'orang-orang' counts),
observed vs within-verse shuffle; compare the VMS (0.88%, O/E 0.99 within line). -> reports/repeat_bibles.json"""
import re, json, random, pathlib, collections, sys, unicodedata
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "rings"))
import alpha_numerals as AN
R = AN.R
def verses(name):
    t = open(R / "data/corpora/bible/raw" / f"{name}.xml", encoding="utf-8", errors="replace").read()
    return [v for v in re.findall(r'<seg id=["\'][^"\']*["\'][^>]*>\s*([^<]*)', t)]
out = {}; rng = random.Random(1)
for f in sorted((R / "data/corpora/bible/raw").glob("*.xml")):
    name = f.stem
    if name in ("Chinese", "Japanese", "Thai", "Vietnamese"): continue   # untokenised; the -tok versions are used
    clean = lambda v: "".join(" " if unicodedata.category(ch)[0] in "PSZ" or ch in "-‐‑–—_" else ch for ch in v.lower())   # keep combining marks (Indic vowel signs)
    V = [[w for w in clean(v).split() if w] for v in verses(name)]
    V = [v for v in V if len(v) > 1]; pairs = sum(len(v) - 1 for v in V)
    if pairs < 20000: continue
    O = sum(a == b for v in V for a, b in zip(v, v[1:]))
    E = 0
    for _ in range(20):
        E += sum(a == b for v in V for s in [rng.sample(v, len(v))] for a, b in zip(s, s[1:]))
    E /= 20
    top = collections.Counter(a for v in V for a, b in zip(v, v[1:]) if a == b).most_common(6)
    out[name] = dict(pairs=pairs, repeats=O, rate=round(100 * O / pairs, 3), oe_verse=round(O / E, 3) if E else None, top=top)
json.dump(out, open(R / "reports/repeat_bibles.json", "w"), indent=1, ensure_ascii=False)
for k, v in sorted(out.items(), key=lambda kv: -kv[1]["rate"])[:25]: print(f"{k:16} {v['rate']:6.3f}%  O/E {v['oe_verse']}  {v['top']}")
print("n", len(out), "median rate", sorted(v["rate"] for v in out.values())[len(out) // 2], "max O/E", max(v["oe_verse"] or 0 for v in out.values()))
