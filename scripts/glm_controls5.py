"""Unstandardised-orthography controls for the local glyph climate (registered NOTES 2026-12-02): the glm_controls4 measure (PU1+PU2 added last)
on Middle English receipts (Henslow + Forme of Cury, scribal spelling), Chaucer (Middle English), Middle High German (Wolfram), and a
multi-author medieval Latin herbal. Each: lowercase letters only, first 35k tokens, wrapped to VMS line/page lengths (genre_wordorder.wrap)."""
import sys, re, json, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "scripts"), str(R)]
import genre_wordorder as GW, glm_controls2_lib as C
from glm_controls4 import measure, BASE
D = R / "data/corpora"
def toks(paths):
    out = []
    for p in paths: out += re.findall(r"[^\W\d_]+", open(D / p, encoding="utf-8").read().lower())
    return out[:35000]
SETS = {"enm receipts (Henslow+Cury)": ["genre/enm_henslow.txt", "genre/enm_cury.txt", "genre/enm_ancient.txt"], "enm Chaucer": ["medieval/enm.txt"],
        "gmh Wolfram": ["medieval/gmh.txt"], "lat medieval herbal (multi-author)": ["medieval/lat_med_herbal.txt"]}
res = {}
for name, paths in SETS.items():
    tk = toks(paths); pg = GW.wrap([tk], 0); pages = [(k, "x", [(l, False, "P") for l in v]) for k, v in pg.items()]
    P = C.split(pages); res[name] = measure(P, BASE); res[name]["tokens"] = len(tk)
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else [round(x, 3) for x in v] if isinstance(v, list) else v) for k, v in res[name].items()}), flush=True)
json.dump(res, open(C.D / "out_glm_controls5.json", "w"), indent=1)
