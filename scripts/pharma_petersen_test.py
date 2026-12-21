"""Run the registered pharma-label test (amendment 2) on the blind-located items. Statistic: idf-weighted exact match of each label word (>= 4 glyphs)
against the matched herbal canvas's own-OCR words; null: 2,000 permutations of the herbal assignment. -> data/out_pharma_petersen.json"""
import sys, json, random, pathlib, re
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / "scripts"))
sys.argv = [sys.argv[0], str(R / "data/pharma/pharma_labels.json")]
import pharma_herbal_power as PH
own = json.load(open(R / "data/ocr/own_transcription.json"))
LOC = {25: "161_071" if False else "161_046", 28: "161_071", 56: "162_019", 94: "174_055", 204: "179_059", 212: "179_097", 213: "179_099", 240: "181_015"}
pairs = {p["frag"]: p for p in json.load(open(R / "data/pharma/petersen_pairs.json"))["pairs"]}
txt = {f"{sc}_{fid}": t for sc, rows in own.items() for fid, t in rows}
items = []; rows = []
for fr, box in LOC.items():
    words = [w for w in re.split(r"[.\s,]+", txt.get(box, "")) if w and "?" not in w and len(w) >= 4]
    hc = pairs[fr]["herbal_canvas"]
    rows.append(dict(frag=fr, box=box, label=txt.get(box), words=words, herbal=pairs[fr]["herbal"], canvas=hc, hits=[w for w in words if w in PH.HS[hc]]))
    for w in words: items.append((w, hc))
h, p, m = PH.test(items, 2000, random.Random(11))
hit_items = sorted({r["frag"] for r in rows if r["hits"]})
out = dict(n_items_located=len(LOC), n_label_words=len(items), H=h, null_mean=m, p=p, distinct_items_hit=len(hit_items), rows=rows)
json.dump(out, open(R / "data/out_pharma_petersen.json", "w"), indent=1)
for r in rows: print(r)
print(f"items {len(LOC)}, label words {len(items)}, H {h:.2f} vs null mean {m:.2f}, p = {p:.3f}, distinct items hit {len(hit_items)}")
