"""Digital Syriac Corpus (Oxford-BYU, srophe/syriac-corpus TEI) -> Classical Syriac c1400 file.
Fetches individual TEI files in repository order (no clone), skipping biblical books (Peshitta), until ~300k words.
Uses body divs except title/rubric; <l>/<p>/<ab> = lines; notes dropped; vowel points and other combining marks stripped (consonantal text)."""
import sys, pathlib, re, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, CAP
import lxml.etree as ET

T = "{http://www.tei-c.org/ns/1.0}"
RAWB = "https://raw.githubusercontent.com/srophe/syriac-corpus/main/"
# Latest authors first (closest to the c.1400 window), then earlier ones, until the cap.
PRIORITY = ["Timothy II", "Gregorius bar Hebraeus", "Dionysius bar Salibi", "Moshe bar Kepha", "Anton of Tagrit", "Joseph Hazzaya",
            "Isaac of Nineveh", "Ishoʿyahb III of Adiabene", "Thomas of Edessa", "Abraham of Nathpar", "John the Solitary"]
BIBLICAL = re.compile(r"Evangelist|Apostle|Peshitta|^Moses|Prophet", re.I)


def fid(p):
    return int(re.search(r"(\d+)\.xml$", p).group(1))


if __name__ == "__main__":
    d = rawdir("syriac")
    full = d / "full"
    full.mkdir(exist_ok=True)
    tree = json.loads((d / "tree.json").read_text())
    def author_of(p):
        h = (d / "heads" / pathlib.Path(p).name)
        m = re.search(r"<author[^>]*>([^<]*)", h.read_text(encoding="utf-8", errors="replace")) if h.exists() else None
        return m.group(1).strip() if m else ""
    def rank(p):
        a = author_of(p)
        return (PRIORITY.index(a) if a in PRIORITY else len(PRIORITY), fid(p))
    paths = sorted((e["path"] for e in tree["tree"] if e["path"].startswith("data/tei/") and e["path"].endswith(".xml")), key=rank)
    out, total, used, authors = [], 0, [], {}
    for p in paths:
        if total > CAP * 1.02:
            break
        f = fetch(RAWB + p, full / pathlib.Path(p).name, delay=0.7)
        try:
            root = ET.parse(str(f)).getroot()
        except ET.XMLSyntaxError:
            continue
        hdr = root.find(f"{T}teiHeader")
        author = (hdr.findtext(f".//{T}titleStmt/{T}author") or "").strip()
        title = " ".join("".join(t.itertext()) for t in hdr.iter(f"{T}title") if t.get("level") == "a")
        if BIBLICAL.search(author) or BIBLICAL.search(title):
            continue
        body = root.find(f".//{T}body")
        if body is None:
            continue
        ET.strip_elements(body, f"{T}note", with_tail=False)
        for x in [x for x in body.iter(f"{T}div") if x.get("type") in ("title", "rubric")]:
            x.getparent().remove(x)
        lines = []
        for el in body.iter(f"{T}l", f"{T}p", f"{T}ab"):
            if el.get("{http://www.w3.org/XML/1998/namespace}lang", "syr") not in ("syr",):
                continue
            t = "".join(el.itertext())
            t = re.sub(r"[ܰ-݊̀-ͯ]", "", t)
            t = re.sub(r"[\u200c\u200d\u0640\u064B-\u0652]", "", t)   # ZWJ/ZWNJ, tatweel elongation, Arabic harakat
            t = re.sub(r"[\[\]():/\\`{}]", " ", t)
            t = re.sub(r"(?<!\w)\d+(?!\w)", " ", t)
            t = re.sub(r"\s+", " ", t).strip()
            if re.search(r"[ܐ-ܯ]{2,}", t):
                lines.append(t)
        w = sum(len(l.split()) for l in lines)
        if w:
            out += lines; total += w
            authors[author] = authors.get(author, 0) + w
            used.append(pathlib.Path(p).stem)
    emit("syc", "digital_syriac_corpus", "Classical Syriac", "Digital Syriac Corpus (Oxford-BYU) TEI: non-biblical works, latest authors first (Timothy II, Bar Hebraeus, Dionysius bar Salibi, Moshe bar Kepha, Isaac of Nineveh, Ishoʿyahb III, ...)",
         "12th-14th c. (Dionysius bar Salibi d.1171, Bar Hebraeus d.1286, Catholicos Timothy II 1318-32)", "religious", "https://github.com/srophe/syriac-corpus/tree/main/data/tei", "CC BY 4.0", False,
         "Literary Classical Syriac by late-medieval authors (Syriac was largely a learned language by then). Files fetched individually (no clone), ordered by author date (latest first; the corpus has little after the 13th c.), biblical (Peshitta) books skipped; titles/rubrics/notes dropped; "
         "vowel points and combining marks stripped to consonantal text; verse numbers dropped. Authors (words): "
         + json.dumps(authors, ensure_ascii=False) + f". Files: {','.join(used)}.", "\n".join(out))
