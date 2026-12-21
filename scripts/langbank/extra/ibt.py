"""IBT Russia 'Parts of the Bible' EPUBs (Kumyk, Nogai, Dargwa, Tabasaran) -> {iso3}_ibt.txt.
EPUB = zip of XHTML (OSIS-generated). Spine order from content.opf. Kept: scripture blocks (p, osis-l* lines) after the first
verse anchor of each book. Dropped: verse/chapter numbers, note-reference sups, headings (h1-h6, osis-title*), TOC blocks,
footnotes and cross-reference sections, book/module introductions, glossary documents, images/tables.
Glossary links (a.osis-reference) are kept as text (they wrap words of the verse)."""
import sys, pathlib, re, zipfile, posixpath
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, cap_units
from lxml import etree, html as lhtml

SRC = [
    ("kum", "Kumyk", "https://ibtrussia.org/sites/default/files/ebm/ebook/657c8yftz/kum_cyrillic_compilation.epub"),
    ("nog", "Nogai", "https://ibtrussia.org/sites/default/files/ebm/ebook/1179ac8b/nog_cyrillic_gen-deut-ruth-esth-ps-prov-jonah-matt-rev.epub"),
    ("dar", "Dargwa", "https://ibtrussia.org/sites/default/files/ebm/ebook/7dcb8df2/dar_cyrillic_ruth-esth-prov-eccl-dan-jonah-matt-acts-rev.epub"),
    ("tab", "Tabasaran", "https://ibtrussia.org/sites/default/files/ebm/ebook/657c98eni/tab_cyrillic_compilation.epub"),
]
VID = re.compile(r"^_?([1-4]?[A-Za-z]+)\.(\d+)\.(\d+)$")
DROP_CLASS = re.compile(r"(xsl-|osis-title|footnote|crossref|crnote|catchword|osis-note|toc|figure|xsl-chapter)")
P = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)


def spine(zf):
    c = etree.fromstring(zf.read("META-INF/container.xml"), P)
    opf = c.xpath("//*[local-name()='rootfile']/@full-path")[0]
    o = etree.fromstring(zf.read(opf), P)
    base = posixpath.dirname(opf)
    man = {i.get("id"): i.get("href") for i in o.xpath("//*[local-name()='item']")}
    return [posixpath.normpath(posixpath.join(base, man[r])) for r in o.xpath("//*[local-name()='itemref']/@idref")]


def lname(e):
    return etree.QName(e).localname if isinstance(e.tag, str) else ""


def extract(zf):
    books = {}   # book -> list of lines (ordered by first appearance)
    order = []
    cur_book = None
    for name in spine(zf):
        if re.search(r"(DICT|glossary|/dict/|titlepage|cover)", name):
            continue
        try:
            root = etree.fromstring(zf.read(name), P)
        except Exception:
            continue
        if root is None:
            continue
        # remove unwanted subtrees
        for e in list(root.iter()):
            if not isinstance(e.tag, str):
                continue
            ln = lname(e); cl = e.get("class") or ""
            et = e.get("{http://www.idpf.org/2007/ops}type") or ""
            if ln in ("sup", "h1", "h2", "h3", "h4", "h5", "h6", "img", "table", "aside", "script", "style", "head") \
               or DROP_CLASS.search(cl) or et in ("footnote", "noteref", "note", "rearnote", "endnote"):
                p = e.getparent()
                if p is None:
                    continue
                inner = [x.get("id") for x in e.iter() if isinstance(x.tag, str) and x.get("id") and VID.match(x.get("id"))]
                if inner:   # removed heading carried a verse anchor (e.g. psalm superscription): keep an empty anchor
                    a = etree.Element("span"); a.set("id", inner[0]); a.tail = e.tail
                    p.replace(e, a)
                    continue
                # keep the tail text
                if e.tail:
                    prev = e.getprevious()
                    if prev is not None:
                        prev.tail = (prev.tail or "") + e.tail
                    else:
                        p.text = (p.text or "") + e.tail
                p.remove(e)
        # walk blocks in document order; verse anchors are spans with id Book.C.V (survive the removal)
        anchors = [x.get("id") for x in root.iter() if isinstance(x.tag, str) and x.get("id") and VID.match(x.get("id"))]
        if not anchors:
            continue   # introductions, maps, glossary
        if VID.match(anchors[0]).group(1) != cur_book:
            cur_book = None   # new book starts in this file: blocks before its first verse are introduction
        for e in root.iter():
            if not isinstance(e.tag, str):
                continue
            ln = lname(e); cl = e.get("class") or ""
            if e.get("id") and VID.match(e.get("id")):
                b = VID.match(e.get("id")).group(1)
                if b != cur_book:
                    cur_book = b
                    if b not in books:
                        books[b] = []; order.append(b)
            is_block = ln == "p" or (ln == "div" and re.match(r"osis-l\d*$|osis-p\d*$|osis-item", cl))
            if not is_block:
                continue
            # skip blocks nested inside an already-taken block
            anc = e.getparent(); nested = False
            while anc is not None:
                al = lname(anc); ac = anc.get("class") or ""
                if al == "p" or (al == "div" and re.match(r"osis-l\d*$|osis-p\d*$|osis-item", ac)):
                    nested = True; break
                anc = anc.getparent()
            if nested:
                continue
            ids = [x.get("id") for x in e.iter() if isinstance(x.tag, str) and x.get("id") and VID.match(x.get("id"))]
            if ids:
                cur_book = VID.match(ids[0]).group(1)
                if cur_book not in books:
                    books[cur_book] = []; order.append(cur_book)
            if cur_book is None:
                continue   # before first verse: introductions
            # a block before the first verse of a newly started book (its intro) would be attributed to the old book;
            # guard: intro paragraphs live in files without verse anchors or before the first anchor in the file.
            txt = re.sub(r"\s+", " ", "".join(e.itertext())).strip()
            if txt:
                books[cur_book].append((name, txt, bool(ids)))
    return books, order


def run():
    for iso, lang, url in SRC:
        D = rawdir("ibt")
        f = fetch(url, D / url.rsplit("/", 1)[1], delay=2)
        zf = zipfile.ZipFile(f)
        books, order = extract(zf)
        units = []
        for b in order:
            # drop leading blocks per file that precede its first verse anchor when the file starts a new book
            lines, seen_file_anchor = [], {}
            for name, txt, has in books[b]:
                if has: seen_file_anchor[name] = True
                lines.append(txt)
            units.append((b, "\n".join(lines)))
        text, used = cap_units(units)
        emit(iso, "ibt", lang, f"IBT 'Parts of the Bible' EPUB ({', '.join(used)})", "modern", "bible", url,
             "CC BY-NC-ND 4.0 (c) Institute for Bible Translation", True,
             "EPUB XHTML scripture blocks in spine order; dropped verse/chapter numbers, section headings, footnotes, "
             "cross-references, book introductions, glossary, TOC. Psalm superscriptions (osis-title) dropped. "
             f"Books: {' '.join(used)}.", text)


def intro_check():
    """debug: print first 3 lines of each book"""
    for iso, lang, url in SRC:
        zf = zipfile.ZipFile(rawdir("ibt") / url.rsplit("/", 1)[1])
        books, order = extract(zf)
        print(iso, order)
        for b in order[:40]:
            print("  ", b, len(books[b]), "|", books[b][0][1][:100])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        intro_check()
    else:
        run()
