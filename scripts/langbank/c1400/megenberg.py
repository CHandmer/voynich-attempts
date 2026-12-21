"""Konrad von Megenberg, Buch der Natur (ed. Pfeiffer 1861) from Bibliotheca Augustana (tha.de) -> c1400 file.
Polite sequential crawl of chapter pages linked from kon_0000.html; paragraphs = <h3> elements; headings (h1/h2/h4), navigation dropped; Latin dropped."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, strip_latin_sentences
import lxml.html

BASE = "https://www.tha.de/~harsch/germanica/Chronologie/14Jh/KonradMegenberg/"

if __name__ == "__main__":
    d = rawdir("megenberg")
    idx = fetch(BASE + "kon_0000.html", d / "kon_0000.html").read_text(encoding="utf-8", errors="replace")
    pages = []
    for p in re.findall(r'href="(kon_[^"#]+\.html)"', idx):
        if p not in pages and p not in ("kon_intr.html", "kon_0000.html"):
            pages.append(p)
    out, nl, nfail, empty, nlatin1 = [], 0, 0, [], 0
    for p in pages:
        try:
            f = fetch(BASE + p, d / p, delay=1.0)
        except Exception as e:
            print("FAIL", p, e, flush=True); nfail += 1; continue
        if not f:
            nfail += 1; continue
        b = f.read_bytes()
        try:
            src = b.decode("utf-8")
        except UnicodeDecodeError:
            src = b.decode("cp1252", errors="replace"); nlatin1 += 1   # some pages are Latin-1 despite meta charset=utf-8
        src = re.sub(r"&(?:amp;)?#(1[2-5][0-9]);", lambda m: bytes([int(m.group(1))]).decode("cp1252", errors="replace"), src)
        doc = lxml.html.fromstring(src)
        hs = doc.xpath("//div[@class='contentus']//h3")
        if not hs:
            empty.append(p)
        for h in hs:
            t = h.text_content().replace("\xa0", " ")
            t = re.sub(r"[\x80-\x9f]", lambda m: bytes([ord(m.group())]).decode("cp1252", errors="replace"), t)
            t = re.sub(r"\s+", " ", t).strip()
            t = re.sub(r"(?<!\w)\d+(?!\w)", " ", t)
            t = re.sub(r"\s+", " ", t).strip()
            if not re.search(r"[^\W\d_]{2,}", t):
                continue
            if is_latin(t, 0.5, 3):
                nl += 1; continue
            if len(t.split()) > 10:
                t, k = strip_latin_sentences(t, 0.5, 4); nl += k
            if t:
                out.append(t)
    print("pages", len(pages), "failed", nfail, "no-h3", len(empty), empty[:40], flush=True)
    emit("gmh", "megenberg_buch_natur_pfeiffer", "Middle High German (Bavarian), normalised edition", "Konrad von Megenberg, Das Buch der Natur (1348-50), ed. F. Pfeiffer 1861, Bibliotheca Augustana",
         "1348-1350", "herbal", BASE + "kon_0000.html", "Public-domain 1861 edition; site states no reuse licence", True,
         f"Pfeiffer's normalised MHG-style spelling (circumflexes etc.), not diplomatic; {len(pages)} pages crawled; chapter headings, numbers and navigation dropped; "
         f"{nl} Latin lines/sentences dropped; {nfail} pages failed to download, {len(empty)} pages had no text paragraphs. Windows-1252 C1 entities (e.g. &#156; = oe) mapped; {nlatin1} pages served as Latin-1 despite utf-8 meta were decoded as cp1252. The {len(empty)} no-text pages are book/section title pages. Natural history (humans, animals, plants, stones, astronomy); overlaps the diplomatic ReF excerpt c1400_gmh_ref_megenberg_buch_natur.",
         "\n".join(out))
