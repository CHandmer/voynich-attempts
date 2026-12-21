"""Dashboard chat #7 (2026-11-25): where each transcribed line sits on the scan, for hover-linking text and image.
Our own OCR line fragments (data/ocr/frags/_meta.json, boxes in full-scan pixels) joined to ZL folio/line by data/ocr/frags_match.json.
Kept only when the fragment's machine reading is close to the matched ZL line (normalised edit distance <= .35); a line can have several
fragments. -> site/data/boxes.json {canvas: [[folio, loc, x0, y0, x1, y1], ...]}. python -I."""
import json, pathlib, collections
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
meta = json.load(open(D / "ocr/frags/_meta.json")); match = json.load(open(D / "ocr/frags_match.json"))
pages = {p["i"]: p for p in json.load(open(R / "site/data/pages.json"))}
out = collections.defaultdict(list); drop = collections.Counter()
for m in match:
    b = meta.get(m["frag"], {}).get("bbox"); ci = int(m["frag"].split("_")[0]); p = pages.get(ci)
    if not b or not p: drop["no box/page"] += 1; continue
    if m["nd"] > 0.35: drop["poor match"] += 1; continue
    if m["folio"] not in p["folios"] or b[2] > p["w"] * 1.02 or b[3] > p["h"] * 1.02: drop["outside page"] += 1; continue
    out[str(ci)].append([m["folio"], m["loc"], *map(int, b)])
json.dump(dict(out), open(R / "site/data/boxes.json", "w"), separators=(",", ":"))
print("pages", len(out), "boxes", sum(map(len, out.values())), "dropped", dict(drop))
