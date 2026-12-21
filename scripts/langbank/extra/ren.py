"""ReN (Referenzkorpus Mittelniederdeutsch/Niederrheinisch v1.1, fdr.uni-hamburg.de record 9195) -> gml_ren.txt.
Source: CorAXML_1.1.zip (annotated subcorpus; per-text header + tokens). Uses the normalised-word layer (mod/@utf: word units
re-joined across line breaks, abbreviations expanded, original spelling). Only texts with language == mittelniederdeutsch
(7 Low Rhenish texts excluded). Dropped tokens: punctuation ($.,$; etc.), foreign material FM (mostly Latin), OA/XY,
editorial note tokens (*...*). One line per annotated sentence (boundary=Satz).
Sampling: two-level water-filling -- equal word budget per topic (Recht/Poesie/Religion/Wissenschaft/Alltag), then within a
topic an equal cap per document, each document contributing its first N words (whole sentences)."""
import sys, pathlib, re, zipfile, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, CAP
from lxml import etree

D = rawdir("ren")
z = fetch("https://www.fdr.uni-hamburg.de/record/9195/files/CorAXML_1.1.zip?download=1", D / "CorAXML_1.1.zip")
zf = zipfile.ZipFile(z)
SKIP_POS = ("FM", "OA", "XY")
docs = []
for n in sorted(zf.namelist()):
    if "/ReN_anno_" not in n or not n.endswith(".xml"):
        continue
    root = etree.fromstring(zf.read(n), etree.XMLParser(huge_tree=True, resolve_entities=False, no_network=True))
    hdr = {}
    h = root.find("header")
    for ln in (h.text or "").splitlines() if h is not None else []:
        if ":" in ln:
            k, v = ln.split(":", 1); hdr[k.strip()] = v.strip()
    if hdr.get("language") != "mittelniederdeutsch":
        continue
    sents, cur, nfm = [], [], 0
    for mod in root.iter("mod"):
        pos = mod.find("pos"); pos = pos.get("tag") if pos is not None else ""
        tr = mod.get("trans", ""); w = (mod.get("utf") or "").strip()
        b = mod.find("boundary")
        if pos.startswith("$") or tr.startswith("*") or not w:
            pass
        elif pos.startswith(SKIP_POS):
            nfm += 1
        elif re.search(r"\w", w):
            cur.append(w.replace(" ", ""))
        if b is not None and b.get("tag") == "Satz" and cur:
            sents.append(" ".join(cur)); cur = []
    if cur:
        sents.append(" ".join(cur))
    nw = sum(len(s.split()) for s in sents)
    docs.append(dict(name=pathlib.Path(n).stem, title=hdr.get("text_ReN", ""), topic=hdr.get("topic", "?"),
                     time=hdr.get("time", ""), place=hdr.get("place", ""), sents=sents, words=nw, fm=nfm))

def waterfill(sizes, budget):
    """largest c with sum(min(s,c)) <= budget"""
    if sum(sizes) <= budget: return max(sizes) if sizes else 0
    lo, hi = 0, max(sizes)
    while lo < hi:
        m = (lo + hi + 1) // 2
        if sum(min(s, m) for s in sizes) <= budget: lo = m
        else: hi = m - 1
    return lo

topics = sorted({d["topic"] for d in docs})
tot = {t: sum(d["words"] for d in docs if d["topic"] == t) for t in topics}
tcap = waterfill(list(tot.values()), CAP)
picked, lines = [], []
for t in topics:
    td = [d for d in docs if d["topic"] == t]
    dcap = waterfill([d["words"] for d in td], min(tot[t], tcap))
    for d in td:
        n = 0; take = []
        for s in d["sents"]:
            k = len(s.split())
            if n + k > dcap and n > 0: break
            take.append(s); n += k
        lines += take
        picked.append(dict(doc=d["name"], topic=t, time=d["time"], place=d["place"], words=n, of=d["words"]))
text = "\n".join(lines) + "\n"
# hard cap (water-filling allows the first over-long sentence)
ws = text.split()
if len(ws) > CAP:
    out, n = [], 0
    for ln in lines:
        k = len(ln.split())
        if n + k > CAP: break
        out.append(ln); n += k
    text = "\n".join(out) + "\n"
(D / "ren_sample_docs.json").write_text(json.dumps(picked, ensure_ascii=False, indent=0), encoding="utf-8")
bytopic = {t: sum(p["words"] for p in picked if p["topic"] == t) for t in topics}
emit("gml", "ren", "Middle Low German", "ReN Referenzkorpus Mittelniederdeutsch/Niederrheinisch v1.1 (annotated subcorpus, sample)",
     "historical", "other", "https://www.fdr.uni-hamburg.de/record/9195", "CC BY 4.0", False,
     f"CorAXML normalised word layer (mod/@utf; abbreviations expanded, original spelling, line-break hyphenation re-joined). "
     f"{len(picked)} Middle Low German texts (7 Low Rhenish excluded), first N words of each, balanced by topic: "
     f"{json.dumps(bytopic, ensure_ascii=False)}; per-document list in raw/extra/ren/ren_sample_docs.json. "
     f"Dropped punctuation, FM/OA/XY tokens (Latin and other foreign material, {sum(d['fm'] for d in docs)} tokens in full corpus), "
     f"editorial note tokens. One line per annotated sentence. Mixed genres: law (Recht), verse/literary (Poesie), religious, "
     f"science/practical (Wissenschaft), letters/everyday (Alltag); 13th-17th c. Overlap: includes the first ~2.2k words "
     f"of Lüb._Reynke_1498 (same print as gml_reynke-wikisource) and of Reinke_de_Vos_1539 (Rostock print).",
     text)
print(len(docs), "docs;", bytopic)
