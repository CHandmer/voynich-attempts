"""Wikisource texts via MediaWiki parse API (rendered HTML, so transclusions resolve) -> c1400 files.
Removes header/navigation templates, page numbers, footnote markers/lists, headings, index pages, verse/section numbers."""
import sys, pathlib, re, json, urllib.parse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin
from wikisource_fetch import PAGES
import lxml.html

DROP_XPATH = ("//*[@id='headerContainer'] | //*[contains(@class,'ws-noexport')] | //*[contains(@class,'noprint')] | "
              "//*[contains(@class,'pagenum')] | //sup | //*[contains(@class,'references')] | //*[contains(@class,'mw-editsection')] | "
              "//h1 | //h2 | //h3 | //h4 | //h5 | //h6 | //*[contains(@class,'toc')] | //table | //*[contains(@class,'reference')] | "
              "//*[contains(@class,'mw-empty-elt')] | //style | //*[contains(@class,'linenum')] | //*[contains(@class,'wst-linenum')] | "
              "//*[contains(@class,'ws-summary')] | //*[contains(@class,'searchaux')]")
BLOCK = {"p", "div", "li", "dd", "dt", "dl", "ul", "ol", "blockquote", "center", "pre"}

CFG = {
    "bonvesin": ("lmo", "bonvesin", "Old Lombard (Milanese)", "Bonvesin de la Riva, vernacular poems (Libro delle Tre Scritture, Disputationes, Vita Alexii, De passione Iob, etc.)",
                 "c.1270-1315", "verse", "Text as on it.wikisource (Contini-based edition); 'Le meraviglie di Milano' excluded (modern Italian translation of a Latin work); "
                 "Latin titles/rubrics removed; editorial bracket supplements [x] removed; verse line numbers removed."),
    "morea": ("gkm", "chronicle_morea", "Medieval Greek (vernacular)", "Chronicle of Morea (Greek version), el.wikisource", "14th c.", "chronicle",
              "Verse lines; section numbers/§ markers and headings removed; [..] supplements kept without brackets. Edition not stated on Wikisource (probably Schmitt 1904, MS H/P); polytonic."),
    "machairas": ("gkm", "machairas_kronaka", "Medieval Greek (Cypriot)", "Leontios Machairas, Exegesis tes glykeias choras Kyprou (Kronaka), el.wikisource", "c.1426-1432 (events to 1458)", "chronicle",
                  "Paragraph (§) numbers and headings removed; editorial [..] supplements and (..) abbreviation expansions kept without brackets; Greek numeral letters retained; edition not stated (probably Dawkins 1932)."),
    "erotokritos": ("ell", "erotokritos", "Cretan Greek", "Vitsentzos Kornaros, Erotokritos (5 books), el.wikisource", "c.1600 (first print 1713)", "verse",
                    "Verse lines; trailing line numbers and headings removed; monotonic accentuation as on Wikisource. Later than the c.1400 window."),
    "korkut": ("ota", "dede_korkut", "Old Anatolian/Oghuz Turkish (Latin transcription)", "Kitâb-ı Dedem Korkut (Dresden MS), tr.wikisource transcription, 12 tales + preface",
               "16th c. MS (stories older)", "literary", "Transcription from the Dresden MS facsimile on tr.wikisource (transcriber not credited); headers, page numbers, notes removed. "
               "Latin-script transcription of an Arabic-script original; transcription conventions affect character statistics."),
}


def parse_url(lang, title):
    return f"https://{lang}.wikisource.org/w/api.php?action=parse&format=json&prop=text&formatversion=2&page={urllib.parse.quote(title)}"


def html_lines(h):
    doc = lxml.html.fromstring(h)
    for el in doc.xpath(DROP_XPATH):
        if el.getparent() is not None:
            el.drop_tree()
    for br in doc.iter("br"):
        br.tail = "\n" + (br.tail or "")
    for el in doc.iter():
        if isinstance(el.tag, str) and el.tag in BLOCK:
            el.text = "\n" + (el.text or "")
            el.tail = "\n" + (el.tail or "")
    return doc.text_content().splitlines()


def clean(l, key):
    l = l.replace("\xa0", " ")
    l = re.sub(r"^\s*§\s*\d+\.?\s*-?\s*", "", l)
    l = re.sub(r"\s+\d+\s*$", "", l)                  # trailing verse numbers
    l = re.sub(r"^\s*\d+\s*\.?\s+", "", l)             # leading numbers
    l = re.sub(r"(?<!\w)\d+(?!\w)", " ", l)
    l = re.sub(r"\[\s*§\s*\]\s*\.?", "", l).replace("§", "")
    if key in ("morea", "machairas", "erotokritos"):
        l = re.sub(r"[\[\]]", "", l)                      # editorial supplements: keep text, drop brackets
        l = re.sub(r"\((\w{1,6})\)", r"\1", l)            # expanded abbreviations, e.g. τοὺ(ς)
    if key == "bonvesin":
        l = re.sub(r"\[[^\]]{0,4}\]", "", l)          # editorial supplements
        l = l.replace("[", "").replace("]", "")
    return re.sub(r"\s+", " ", l).strip()


def build(key):
    lang, _ = PAGES[key]
    d = rawdir(f"wikisource/{key}")
    order = json.loads((d / "_order.json").read_text())
    out, dropped_lat = [], 0
    for t in order:
        if any(o.startswith(t + "/") for o in order):
            continue                                     # index page
        p = fetch(parse_url(lang, t), d / ("parse_" + re.sub(r"[^\w]+", "_", t)[:120] + ".json"), delay=1.0)
        h = json.loads(p.read_text())["parse"]["text"]
        for l in html_lines(h):
            l = clean(l, key)
            if not l or not re.search(r"[^\W\d_]{2,}", l):
                continue
            if key in ("bonvesin",) and is_latin(l, 0.5, 2):
                dropped_lat += 1; continue
            out.append(l)
        out.append("")
    txt = re.sub(r"\n{2,}", "\n", "\n".join(out)).strip()
    return txt, dropped_lat


if __name__ == "__main__":
    for key in sys.argv[1:] or CFG:
        iso3, slug, language, work, date, genre, notes = CFG[key]
        txt, nl = build(key)
        lang = PAGES[key][0]
        src = f"https://{lang}.wikisource.org/wiki/" + urllib.parse.quote(PAGES[key][1][0].replace(" ", "_"))
        emit(iso3, slug, language, work, date, genre, src, "CC BY-SA 4.0 (Wikisource)", False,
             notes + (f" {nl} Latin lines dropped." if nl else ""), txt)
