"""Pick single-folio scans whose ZL loci are all paragraph text (P*), for the OCR pilot/training set."""
import sys, json, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from vms.ivtff import parse
D = pathlib.Path(__file__).resolve().parents[1] / "data"
idx = json.load(open(D / "scans/index.json")) if (D / "scans/index.json").exists() else None
m = json.load(open(D / "scans/manifest.json"))
labels = [c["label"]["none"][0] for c in m["items"]]
L = parse(D / "raw/ZL3b-n.txt")
bypage = {}
for l in L: bypage.setdefault(l.page, []).append(l)
sel = []
for i, lab in enumerate(labels):
    if not re.fullmatch(r"\d+[rv]", lab): continue
    pg = "f" + lab; ls = bypage.get(pg, [])
    if not ls: continue
    if all(l.ltype.startswith("P") for l in ls):
        n_q = sum("?" in l.text for l in ls)
        sel.append(dict(i=i, page=pg, lines=len(ls), lines_with_unknown=n_q, lang=ls[0].props.get("L"),
                        hand=ls[0].props.get("H"), illus=ls[0].props.get("I"), quire=ls[0].props.get("Q"),
                        drawing_breaks=sum("<->" in l.text for l in ls)))
json.dump(sel, open(D / "ocr_pages.json", "w"), indent=0)
from collections import Counter
print(len(sel), "pages,", sum(s["lines"] for s in sel), "lines")
print("lang", Counter(s["lang"] for s in sel), "hand", Counter(s["hand"] for s in sel), "illus", Counter(s["illus"] for s in sel))
