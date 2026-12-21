"""CELT TEI XML (one file per text, celt.ucc.ie/texts/xml/{ID}.xml; one request instead of crawling text00N.html pages)
-> sga_celt-tbc1.txt (Tain Bo Cuailnge Rec. I, G301012), mga_celt-acallam.txt (Acallamh na Senorach I, G303000).
Kept: body text of <p>, <l> (one output line per paragraph / verse line). Dropped: teiHeader, <head>, <note>, <frn>
(foreign = Latin), milestones/page/line breaks, <corr sic>-variants keep the corrected reading. Custom entities
(&fdot; etc. = dotted consonants) mapped to letter + combining dot above, NFC."""
import sys, pathlib, re, html, html.entities, unicodedata
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, cap_units
from lxml import etree

D = rawdir("celt")


def ent(m):
    n = m.group(1)
    if n in ("amp", "lt", "gt", "quot", "apos"):
        return m.group(0)
    if re.fullmatch(r"[A-Za-z]dot", n):
        return n[0] + "̇"
    if n == "ampersir":
        return "&amp;"
    if n + ";" in html.entities.html5:
        return html.entities.html5[n + ";"].replace("&", "&amp;")
    print("unknown entity", n)
    return " "


def load(cid):
    f = fetch(f"https://celt.ucc.ie/texts/xml/{cid}.xml", D / f"{cid}.xml", delay=2)
    raw = f.read_bytes().decode("iso-8859-1")
    raw = re.sub(r"<\?xml[^>]*\?>", "", raw)
    raw = re.sub(r"<!DOCTYPE.*?\]>", "", raw, flags=re.S)
    raw = re.sub(r"&([A-Za-z0-9]+);", ent, raw)
    root = etree.fromstring(raw.encode("utf-8"), etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True))
    return root


def strip_preserving_tail(root, tags):
    n = {}
    for e in list(root.iter(*tags)):
        n[e.tag] = n.get(e.tag, 0) + len("".join(e.itertext()).split())
        p = e.getparent()
        if p is None: continue
        if e.tail:
            prev = e.getprevious()
            if prev is not None: prev.tail = (prev.tail or "") + e.tail
            else: p.text = (p.text or "") + e.tail
        p.remove(e)
    return n


def norm(t):
    t = unicodedata.normalize("NFC", re.sub(r"\s+", " ", t)).strip()
    t = t.replace("|", " ")
    t = re.sub(r"\s+([,;:!?]|\.(?!\w))", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def serial(e, out, buf):
    """walk e; <l> and <p> boundaries flush lines; milestones count as spaces"""
    BLOCK = ("p", "l", "lg", "sp", "div", "div0", "div1", "div2", "div3", "trailer", "text", "body", "group")
    if e.tag in ("lb", "pb", "mls", "milestone", "cb"):
        buf.append(" ")
    else:
        if e.tag in BLOCK:
            flush(out, buf)
        if e.text: buf.append(e.text)
        for c in e:
            if isinstance(c.tag, str):
                serial(c, out, buf)
            if c.tail: buf.append(c.tail)
        if e.tag in BLOCK:
            flush(out, buf)


def flush(out, buf):
    t = norm("".join(buf)); buf.clear()
    if re.search(r"\w", t): out.append(t)


def lines_of(root):
    body = root.find(".//text")
    n = strip_preserving_tail(body, ["head", "note", "frn", "sic", "orig", "del", "fw", "bibl", "foreign", "rdg", "witness", "gap"])
    for tag in ("lb", "pb", "mls", "milestone", "cb"):
        for e in body.iter(tag):
            e.tail = " " + (e.tail or "")
    out, buf = [], []
    serial(body, out, buf); flush(out, buf)
    return out, n


def run():
    for cid, iso, slug, lang, work, period_note in [
        ("G301012", "sga", "celt-tbc1", "Old Irish / early Middle Irish", "Tain Bo Cuailnge Recension I (ed. C. O'Rahilly), CELT G301012", "LU c.1100"),
        ("G303000", "mga", "celt-acallam", "Middle Irish", "Acallamh na Senorach I (after Stokes 1900), CELT G303000", "c.1200"),
    ]:
        root = load(cid)
        lines, n = lines_of(root)
        text, used = cap_units([(cid, "\n".join(lines))])
        emit(iso, slug, lang, work, "historical", "literary", f"https://celt.ucc.ie/published/{cid}/index.html",
             "CELT: available with prior consent of the CELT programme for academic research and teaching only; hardcopy (c) RIA/DIAS",
             True,
             f"Single TEI XML file from celt.ucc.ie/texts/xml/{cid}.xml (same text as the paged HTML). One line per <p>/<l> (prose around embedded verse kept as its own lines). "
             f"Dropped header, headings, notes, Latin <frn> runs ({n.get('frn', 0)} words), sic/orig variants and <rdg> variant readings (kept corrections/lemmata), "
             f"deletions. Dotted consonants rendered with combining dot above (NFC). Private statistical use only.", text)


if __name__ == "__main__":
    run()
