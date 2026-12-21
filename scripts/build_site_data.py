"""site/data/pages.json: one record per scan (manifest order) with folio ids, page variables, ZL + Takahashi lines,
and OCR lines when available (data/ocr/site_ocr.json)."""
import json, re, pathlib
R = pathlib.Path(__file__).resolve().parents[1]; D = R / "data"
m = json.load(open(D / "scans/manifest.json"))
NOTES = {}   # ZL's per-folio comment lines and inline comments (plant IDs, non-Voynich writing such as the f116v marginalia)
def read_ivtff(path, notes=None):
    pages, lines = {}, {}; cur = None
    for raw in open(path, encoding="latin-1"):
        raw = raw.rstrip("\n")
        mm = re.match(r"^<(f\w+)>\s*<!(.*)>", raw)
        if mm:
            cur = mm.group(1); pages[cur] = dict((kv.split("=")[0].lstrip("$"), kv.split("=")[1]) for kv in mm.group(2).split() if "=" in kv); continue
        if notes is not None and cur:
            if raw.startswith("#"):
                t = raw[1:].strip()
                if t and not re.fullmatch(r"page \d+|end of file", t): notes.setdefault(cur, []).append(t)
            elif raw.startswith("<"):
                notes.setdefault(cur, []).extend("[in line] " + c.strip() for c in re.findall(r"<!([^>]*)>", raw) if not re.fullmatch(r"\s*@\d+;\s*", c))
        mm = re.match(r"^<(f\w+)\.(\w+),(.)(\w+)>\s*(.*)$", raw)
        if mm:
            t = re.sub(r"<![^>]*>", "", mm.group(5)); t = t.replace("<->", " | ")
            t = re.sub(r"<[^>]*>", "", t)
            lines.setdefault(mm.group(1), []).append([mm.group(2), mm.group(4), t])
    return pages, lines
zp, zl = read_ivtff(D / "raw/ZL3b-n.txt", NOTES); _, it = read_ivtff(D / "raw/IT2a-n.txt")
ocr = json.load(open(D / "ocr/site_ocr.json")) if (D / "ocr/site_ocr.json").exists() else {}
ILL = dict(A="astronomical", B="biological", C="cosmological", H="herbal", P="pharmaceutical", S="stars/recipes", T="text only", Z="zodiac")
out = []
for i, c in enumerate(m["items"]):
    lab = c["label"]["none"][0]
    body = c["items"][0]["items"][0]["body"]
    ids = re.findall(r"(\d+[rv])", lab)
    folios = [f for f in zp if any(re.fullmatch(f"f{x}\\d*", f) for x in ids)] if ids else []
    if "85v" in ids or "86r" in ids: folios.append("fRos")   # ZL names the Rosettes foldout fRos, not by folio number; Takahashi has no text for it
    rec = dict(i=i, label=lab, w=body["width"], h=body["height"], folios=folios)
    if folios:
        p = zp[folios[0]]
        rec.update(lang=p.get("L"), hand=p.get("H"), quire=p.get("Q"), section=ILL.get(p.get("I"), p.get("I")))
        rec["zl"] = {f: zl.get(f, []) for f in folios}; rec["it"] = {f: it.get(f, []) for f in folios}
        rec["ocr"] = {f: ocr[f] for f in folios if f in ocr}
        nt = {f: NOTES[f] for f in folios if NOTES.get(f)}
        if nt: rec["notes"] = nt
    out.append(rec)
json.dump(out, open(R / "site/data/pages.json", "w"), separators=(",", ":"))
print(len(out), "pages;", sum(1 for r in out if r["folios"]), "with transliteration")
