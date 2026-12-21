"""Folio-level train/val/test split of aligned lines, stratified by Davis hand. Geometry filter only (model-free).
Writes data/ocr/split/{train,val,test,test_all}.txt. test_all = held-out lines without the geometry filter."""
import json, glob, pathlib, numpy as np
from PIL import Image
D = pathlib.Path(__file__).resolve().parents[1] / "data"
rep = [r for r in json.load(open(D / "ocr/build_report.json")) if r["ok"]]
byhand = {}
for r in sorted(rep, key=lambda r: int(r["page"][1:-1]) * 2 + (r["page"][-1] == "v")): byhand.setdefault(r["hand"], []).append(r["page"])
split = {}
for h, pgs in byhand.items():
    for k, p in enumerate(pgs): split[p] = "test" if k % 7 == 3 else "val" if k % 7 == 6 else "train"
out = {s: [] for s in ["train", "val", "test", "test_all"]}; stats = {}
for p in sorted(glob.glob(str(D / "ocr/lines/*.png"))):
    pg = pathlib.Path(p).stem.split("_")[0]; t = open(p[:-4] + ".gt.txt").read(); n = len(t.replace(" ", ""))
    s = split.get(pg)
    if s is None or "?" in t or n < 3: continue
    w, h = Image.open(p).size; a = w / h / n
    if s == "test": out["test_all"].append(p)
    if 0.22 <= a <= 0.40: out[s].append(p)
    stats.setdefault(s, [0, 0]); stats[s][0] += 1; stats[s][1] += 0.22 <= a <= 0.40
(D / "ocr/split").mkdir(exist_ok=True)
for s, L in out.items(): open(D / f"ocr/split/{s}.txt", "w").write("\n".join(L) + "\n")
print({s: len(L) for s, L in out.items()}, "kept/total by split:", stats)
print("test folios:", sorted(p for p, s in split.items() if s == "test"))
json.dump(split, open(D / "ocr/split/folio_split.json", "w"), indent=0)
