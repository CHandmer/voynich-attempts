"""POST-HOC confound check for the line-unit co-occurrence result: paragraph-first lines are rich in p/f.
(a) VMS with paragraph-first lines blanked (adjacency of the others kept); (b) also with gallows feature where p->k, f->t
(so only 'which gallows family' counts); (c) per Currier language. -> data/out_line_cooccurrence_check.json"""
import sys, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import line_cooccurrence as LC, shootout as S
from vms.ivtff import parse
pages = {}
for l in parse(R / "data/raw/ZL3b-n.txt"):
    if not l.ltype.startswith("P"): continue
    ws = [w for w in l.words if "?" not in w and "*" not in w]
    if not ws: continue
    pages.setdefault(l.page, []).append([] if l.para_start else ws)
LC.FEATS["gallows_pk"] = lambda w: {"p": "k", "f": "t"}.get(LC.gal(w), LC.gal(w))
LC.FEATS["has_pf"] = lambda w: any(c in "pf" for c in w)
res = {"VMS no para-first": LC.run(pages, "noPara"),
       "VMS A no para-first": LC.run({k: v for k, v in pages.items() if S.LANG[k] == "A"}, "noPara A"),
       "VMS B no para-first": LC.run({k: v for k, v in pages.items() if S.LANG[k] == "B"}, "noPara B")}
json.dump(res, open(R / "data/out_line_cooccurrence_check.json", "w"), indent=1)
