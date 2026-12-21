"""Glyph streams for the compression ladder. Each corpus -> {"train","val","test"} strings for stream S (spaces and
newlines), and N (spaces removed, newlines kept). VMS splits by folio (OCR split); languages by 1500-char blocks."""
import sys, json, pathlib, zlib, re
R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "scripts"))
from vms.ivtff import parse
import longrange as LR
def _sp(f, split0):
    if f in split0: return split0[f]
    r = zlib.crc32(f.encode()) % 7
    return "test" if r == 3 else "val" if r == 6 else "train"
def vms(lang=None):
    split0 = json.load(open(R / "data/ocr/split/folio_split.json")); pages = {}; L = {}
    for l in parse(R / "data/raw/ZL3b-n.txt"):
        if not l.ltype.startswith("P") or "?" in l.text or "*" in l.text or not l.words: continue
        if lang and l.props.get("L") != lang: continue
        pages.setdefault(l.page, []).append(" ".join(l.words))
    d = {"train": [], "val": [], "test": []}
    for f, ls in pages.items(): d[_sp(f, split0)].append("\n".join(ls) + "\n")
    return {k: "".join(v) for k, v in d.items()}
def lang(fname, total):
    b = LR.lang_blocks(fname, total)
    return {k: LR.join(b, {k}) for k in ("train", "val", "test")}
def nospace(d): return {k: v.replace(" ", "") for k, v in d.items()}
def corpora():
    v = vms(); N = sum(map(len, v.values()))
    c = {"VMS": v, "VMS A": vms("A"), "VMS B": vms("B"), "Latin": lang("pg23306.txt", N), "Italian": lang("pg1012.txt", N)}
    if len(c["Latin"]["train"]) + len(c["Latin"]["test"]) < 0.8 * N:   # top up Latin with Pliny as in earlier tests
        t = LR.lang_blocks("pg23306.txt", N); t2 = LR.lang_blocks("pliny_norm.txt", N - sum(len(x) for _, x in t))
        c["Latin"] = {k: LR.join(t + t2, {k}) for k in ("train", "val", "test")}
    return c
