"""Rhyddiaith Gymraeg 1300-1425 / Welsh Prose 1300-1425 (Cardiff) -> wlm_welshprose.txt.
Diplomatic MS-page HTML. Sample: all texts of all 11 genres (texts.php?genre=..), first listed witness of each,
round-robin over genres; each text read from its start line, following the page's own next-page link, until the next
text's start marker (span.text) or a per-text cap (PER_TEXT words), until the 300k total cap.
Markup handling: nospace '|' joins, hyphen-editorial '+' / hyphen-double join across the line break, insertion marks
(imark), paragraph marks (pmark '[') -> paragraph break, text-start '*' removed, supralinear additions and expansions kept,
deletions (class contains 'del'/'strike') dropped. Polite: sequential, 1.5 s between requests, cached pages.
usage: welsh_prose.py crawl | build | classes"""
import sys, pathlib, re, html, json, collections, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, CAP
from lxml import html as lh

D = rawdir("welsh_prose")
BASE = "https://rhyddiaithganoloesol.cardiff.ac.uk/en/"
GENRES = ["medical", "law", "history", "religious", "mabinogion", "romance", "wisdom", "nat-hist", "geography",
          "genealogy", "grammar"]
PER_TEXT = 6000
MAXPAGES_TEXT = 60


def texts():
    out = collections.OrderedDict()
    for g in GENRES:
        f = fetch(f"{BASE}texts.php?genre={g}", D / "genres" / f"{g}.html", delay=1.5)
        doc = lh.fromstring(f.read_bytes().decode("utf-8", errors="replace"))
        lst = []
        for tr in doc.xpath("//tr"):
            b = tr.xpath(".//b")
            a = tr.xpath(".//a[contains(@href,'ms-page.php')]")
            title = (b[0].text_content().strip() if b else "")
            if title and a:
                m = re.search(r"ms=([^&]+)&(?:amp;)?page=([^&]+)&(?:amp;)?l=(\w+)", a[0].get("href"))
                lst.append(dict(title=title, ms=m.group(1), page=m.group(2), line=m.group(3), genre=g,
                                witness=a[0].text_content().strip()))
        out[g] = lst
    return out


OFFLINE = False


def page(ms, pg):
    if OFFLINE and not (D / ms / f"{pg}.html").exists():
        return None
    f = fetch(f"{BASE}ms-page.php?ms={ms}&page={pg}", D / ms / f"{pg}.html", delay=1.5)
    return lh.fromstring(f.read_bytes().decode("utf-8", errors="replace")) if f else None


def next_page(doc):
    for a in doc.xpath("//table[@id='pagenav']//a"):
        if "»" in a.text_content() or "&raquo;" in a.text_content():
            m = re.search(r"page=([^&]+)", a.get("href"))
            return m.group(1) if m else None
    return None


def line_text(div):
    """returns (text, joins_next, para_marks, text_markers)"""
    markers = [s.get("data-text") for s in div.xpath(".//span[contains(concat(' ',@class,' '),' text ')]")]
    for s in div.xpath(".//span"):
        cl = " " + (s.get("class") or "") + " "
        rep = None
        if " nospace " in cl: rep = "\ue000"
        elif re.search(r" hyphen(-editorial|-double|-single)? ", cl): rep = "\ue001"
        elif " lang " in cl and s.get("data-lang") not in (None, "cy", "wlm"): rep = ""   # Latin etc.
        elif " filler " in cl or " sic " in cl: rep = ""                                   # line fillers ~, sic '*'
        elif " space " in cl: rep = " "
        elif " imark " in cl: rep = ""
        elif " pmark " in cl: rep = "\ue002"
        elif " text " in cl: rep = ""
        elif " linenum " in cl or " pagenum " in cl or " folio " in cl: rep = ""
        elif re.search(r" (del|deletion|strike|struck|cancel)\S* ", cl): rep = ""
        if rep is not None:
            tail = s.tail or ""
            for c in list(s): s.remove(c)
            s.text = rep
            s.tail = tail
    t = div.text_content()
    joins = t.rstrip().endswith("\ue001")
    t = t.replace("\ue001", "")
    t = re.sub(r"\s*\ue000\s*", "", t)
    t = html.unescape(t).replace("\xa0", " ")
    t = re.sub(r"[ \t]+", " ", t).strip()
    return t, joins, markers


def read_text(tx):
    """yield lines of one text"""
    ms, pg, start = tx["ms"], tx["page"], tx["line"]
    words, pages, buf, started = 0, 0, [], False
    while pg and pages < MAXPAGES_TEXT:
        doc = page(ms, pg)
        if doc is None: break
        pages += 1
        for div in doc.xpath("//div[contains(concat(' ',@class,' '),' line ')]"):
            lid = div.get("id") or ""
            if not started:
                if lid.endswith(start) or lid == f"p{pg}{start}":
                    started = True
                else:
                    continue
            t, joins, markers = line_text(div)
            if markers and any(m and m != tx["title"] for m in markers) and buf:
                # next text starts on this line: keep the part before the marker? (line-level: stop here)
                return buf, words, pages
            buf.append((t, joins))
            words += len(t.replace("\ue002", " ").split())
            if words >= PER_TEXT:
                return buf, words, pages
        pg = next_page(doc)
    return buf, words, pages


def assemble(buf):
    s = ""
    for t, joins in buf:
        s += t + ("" if joins else " ")
    paras = [re.sub(r"\s+", " ", p).strip() for p in s.split("\ue002")]
    return [p for p in paras if re.search(r"\w", p)]


def plan():
    T = texts()
    q = {g: list(v) for g, v in T.items()}
    order = []
    while any(q.values()):
        for g in GENRES:
            if q.get(g): order.append(q[g].pop(0))
    return order


def crawl_and_build(build_only=False):
    order = plan()
    total, units, log = 0, [], []
    for tx in order:
        if total >= CAP: break
        if build_only and not (D / tx["ms"] / f"{tx['page']}.html").exists():
            continue
        buf, w, pg = read_text(tx)
        paras = assemble(buf)
        n = sum(len(p.split()) for p in paras)
        if n == 0: continue
        units.append((tx, paras)); total += n
        log.append(dict(title=tx["title"], genre=tx["genre"], witness=tx["witness"], words=n, pages=pg))
        print(f"{total:7d} {tx['genre']:10s} {tx['title'][:40]:40s} {n:6d} w {pg} p", flush=True)
    (D / "sample_texts.json").write_text(json.dumps(log, ensure_ascii=False, indent=0), encoding="utf-8")
    lines, n = [], 0
    for tx, paras in units:
        for p in paras:
            k = len(p.split())
            if n + k > CAP: break
            lines.append(p); n += k
    text = "\n".join(lines) + "\n"
    g = collections.Counter()
    for e in log: g[e["genre"]] += e["words"]
    emit("wlm", "welshprose", "Middle Welsh", "Rhyddiaith Gymraeg 1300-1425 / Welsh Prose 1300-1425 (Cardiff), diplomatic sample",
         "historical", "other", BASE + "texts.php", "not stated (academic site; Cardiff University copyright notice)", True,
         f"Diplomatic transcriptions; {len(log)} texts (first listed witness each; up to {PER_TEXT} words per text from its "
         f"start), round-robin over genres; words by genre {dict(g)}; list in raw/extra/welsh_prose/sample_texts.json. "
         "Joined '|' word-joins and line-break hyphens, dropped insertion marks, text-start asterisks, sic markers, line fillers, "
         "words tagged as another language (data-lang, mostly Latin quotations), page/line "
         "numbers; supralinear additions and expansions kept; paragraph marks -> line breaks. Original MS letter forms "
         "(ỻ, ỽ, ẏ) kept.", text)


def classes():
    c = collections.Counter()
    for f in list(D.glob("*/*.html"))[:400]:
        if f.parent.name == "genres": continue
        for m in re.findall(r'class="([^"]+)"', f.read_text(errors="replace")):
            c[m] += 1
    for k, v in c.most_common(60): print(v, k)


if __name__ == "__main__":
    a = sys.argv[1] if len(sys.argv) > 1 else "build"
    if a == "classes": classes()
    elif a == "crawl": crawl_and_build(False)
    else:
        OFFLINE = True
        crawl_and_build(True)
