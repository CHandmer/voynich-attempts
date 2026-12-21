"""Descriptive replication on OUR OWN OCR (no ZL input except the labelled external checks): (1) glyph-inventory entropy ladder T0-T3,
(2) line-position effects (first/last glyph JSD, shuffle null), (3) agreement of our own-OCR page types (minimal_order_types.page_types,
k-means on word endings) with Currier A/B (ZL page language: external check only). -> data/out_own_ocr_replication.json"""
import sys, json, pathlib, collections
import numpy as np
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
import glyph_inventory_entropy as GIE, line_position as LP
from genre_wordorder import OWN
from minimal_order_types import page_types
out = {}
W = [w for v in OWN.values() for l in v for w in l]
out["entropy"] = {"T0": GIE.ent([list(w) for w in W]), **{k: GIE.ent([GIE.tok(w, u) for w in W]) for k, u in GIE.UNITS.items()}}
for k, v in out["entropy"].items(): print(f"own {k}: A={v['alphabet']} h1={v['h1']:.2f} h2={v['h2']:.2f} h3={v['h3']:.2f} wlen={v['mean_word_len']:.2f}")
lines = [l for v in OWN.values() for l in v if len(l) >= 3]; out["line_position"] = {}
for fn in ("first_glyph", "last_glyph"):
    s, e = LP.measure(lines, LP.feats[fn]); ns, ne = LP.null(lines, LP.feats[fn], 10); out["line_position"][fn] = dict(start=s, end=e, null_start=ns, null_end=ne)
    print(f"own lines ({len(lines)}) {fn}: start {s:.3f} (null {ns:.3f}) end {e:.3f} (null {ne:.3f})")
S, M = collections.Counter(l[0][0] for l in lines), collections.Counter(w[0] for l in lines for w in l[1:-1])
out["start_enrichment"] = {g: (S[g] / sum(S.values())) / (M[g] / sum(M.values())) for g in "pytdkqoscl" if M[g]}
print("line-start enrichment:", {k: round(v, 1) for k, v in out["start_enrichment"].items()})
# (3) page types vs Currier (external check)
from vms.ivtff import parse
cur = collections.defaultdict(collections.Counter)
for l in parse(D / "raw/ZL3b-n.txt"):
    if l.props.get("L") in ("A", "B"): cur[l.page][l.props["L"]] += 1
pages = {str(p["i"]).zfill(3): p for p in json.load(open(R / "site/data/pages.json"))}
T, info = page_types(OWN); rows = []
for sc, t in T.items():
    p = pages.get(sc) or pages.get(str(int(sc)).zfill(3))
    if not p: continue
    c = collections.Counter()
    for f in p["folios"]: c.update(cur.get(f, {}))
    if c: rows.append((int(t), c.most_common(1)[0][0], sum(len(l) for l in OWN[sc])))
ct = collections.Counter((t, c) for t, c, _ in rows); n = len(rows); agree = (ct[(0, "A")] + ct[(1, "B")]) / n
big = [(t, c) for t, c, w in rows if w >= 100]; agree_big = sum((t == 0 and c == "A") or (t == 1 and c == "B") for t, c in big) / len(big)
out["types_vs_currier"] = dict(table={f"{t}{c}": v for (t, c), v in ct.items()}, n=n, agree=agree, n_big=len(big), agree_big=agree_big, edy=info["edy_rate"])
print("own type (0 A-like / 1 B-like) x Currier:", dict(ct), f"agreement {agree:.3f} (n {n}); pages >= 100 words {agree_big:.3f} (n {len(big)})")
json.dump(out, open(D / "out_own_ocr_replication.json", "w"), indent=1, default=float)
