"""Casey 2026-12-07: every single-glyph 'word' in the ZL transliteration whose glyph is one of the f57v ring-3 key signs. -> reports/single_glyph_words.json"""
import re, json, collections, pathlib
R = pathlib.Path(__file__).resolve().parents[3]
KEY = {"o": "1", "l": "2", "d": "3", "r": "4/12", "v": "5", "x": "6", "k": "7", "m": "8", "f": "9", "p": "9", "@169": "10", "t": "11", "@170": "13", "@171": "14", "y": "15", "c": "16", "@172": "17", "I": "16?"}
LOC = {"P": "paragraph text", "L": "label", "C": "circular text", "R": "radial text", "S": "other"}
rows = []
for line in open(R / "data/raw/ZL3b-n.txt", encoding="utf-8", errors="replace"):
    m = re.match(r"<(f\w+)\.(\d+),([@+*=&~])?(\w)(\w)?>\s*(.*)", line)
    if not m: continue
    folio, ln, _, lt, _, body = m.groups()
    body = re.sub(r"<[^>]*>", "", body)
    body = re.sub(r"\[([^:\]]*):[^\]]*\]", r"\1", body)          # first reading of [a:b]
    body = re.sub(r"[{}'!*%$]", "", body)
    toks = [t for t in re.split(r"([.,])", body)]
    words = [t for t in toks if t not in (".", ",", "")]
    for i, w in enumerate(words):
        units = re.findall(r"@\d+;|.", w)
        units = [u.rstrip(";") for u in units]
        if len(units) == 1 and units[0] in KEY:
            g = units[0]
            rows.append(dict(folio=folio, line=int(ln), type=LOC.get(lt, lt), glyph=g, value=KEY[g], pos=i, nwords=len(words),
                             prev=words[i - 1] if i else "", next=words[i + 1] if i + 1 < len(words) else ""))
by_g = collections.Counter(r["glyph"] for r in rows)
by_type = collections.Counter(r["type"] for r in rows)
excl = [r for r in rows if not (r["folio"] == "f57v" and r["line"] == 3)]
by_folio = collections.Counter(r["folio"] for r in excl)
by_g_type = collections.defaultdict(collections.Counter)
for r in excl: by_g_type[r["glyph"]][r["type"]] += 1
# runs: consecutive single-glyph key words in one line (length >= 3), excluding f57v ring 3
runs = []; cur = []
for r in excl:
    if cur and r["folio"] == cur[-1]["folio"] and r["line"] == cur[-1]["line"] and r["pos"] == cur[-1]["pos"] + 1: cur.append(r)
    else:
        if len(cur) >= 3: runs.append(cur)
        cur = [r]
if len(cur) >= 3: runs.append(cur)
out = dict(total=len(rows), total_excl_f57v_ring3=len(excl), by_glyph=dict(by_g.most_common()), by_type=dict(by_type),
           by_glyph_and_type_excl=dict((g, dict(c)) for g, c in by_g_type.items()), top_folios_excl=by_folio.most_common(25),
           runs_ge3=[dict(folio=c[0]["folio"], line=c[0]["line"], type=c[0]["type"], glyphs=" ".join(x["glyph"] for x in c), values=" ".join(x["value"] for x in c)) for c in runs],
           rows=rows)
json.dump(out, open(R / "reports/single_glyph_words.json", "w"), indent=1)
print("total", len(rows), "excluding f57v ring 3:", len(excl)); print("by glyph", dict(by_g.most_common())); print("by type", dict(by_type))
print("by glyph x type (excl):", {g: dict(c) for g, c in by_g_type.items()})
print("folios with most:", by_folio.most_common(15)); print("pages with any:", len(by_folio))
for c in out["runs_ge3"]: print("RUN", c)
