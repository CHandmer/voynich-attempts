"""Histdict (Sofia University) historical corpus -> Middle Bulgarian (13th-15th c.) files. Polite sequential crawl (1.5 s).
Keeps div.real_text/div.body paragraphs; drops page numbers, headings, row numbers, note markers and endnotes. No licence stated -> private."""
import sys, pathlib, re, json
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit
import lxml.html

URL = "https://histdict.uni-sofia.bg/backend/textcorpus/show/{}"
CHRON = {"doc_165", "doc_166", "doc_167", "doc_168", "doc_169"}


def in_window(date):
    d = date.replace("І", "I").replace("Х", "X")
    if re.search(r"XVI(?!I)|16|XVII|17|XVIII|18|XI\b|XII\b|ХІІ", d) and not re.search(r"XIII|XIV|XV\b|XV\s|XV-|XV–|13|14|15", d):
        return False
    return bool(re.search(r"XIII|XIV|XV|13|14|15", d)) and not re.search(r"^XV-XVI|^XV–XVI|^15-16|края на XV", d)


def parse(path):
    doc = lxml.html.fromstring(path.read_bytes().decode("utf-8"))
    body = doc.xpath("//div[@class='real_text']/div[@class='body']")
    if not body:
        return []
    body = body[0]
    for el in body.xpath(".//*[contains(@class,'pagenum')] | .//p[contains(@class,'head')] | .//*[contains(@class,'row_number')] | "
                         ".//*[contains(@class,'note_comment')] | .//*[contains(@class,'targetd')] | .//*[contains(@class,'endnotes')] | .//sup"):
        el.drop_tree()
    out = []
    for p in body.iter("p"):
        t = re.sub(r"\s+", " ", p.text_content()).strip()
        t = re.sub(r"(?<!\w)\d+(?!\w)", " ", t)
        t = t.replace("|", "")                                   # MS line-break marker inside words
        t = re.sub(r"[\ue000-\uf8ff]", "", t)                  # private-use font glyphs (mostly diacritics)
        t = re.sub(r"[()]", "", t)                               # abbreviation expansions unwrapped
        t = re.sub(r"\s+", " ", t).strip()
        if re.search(r"[^\W\d_]{2,}", t):
            out.append(t)
    return out


if __name__ == "__main__":
    d = rawdir("histdict")
    rows = json.loads((d / "list.json").read_text())
    sel = [r for r in rows if r["orth"].startswith("Среднобългарски") and in_window(r["date"])]
    chron, rel, used_c, used_r = [], [], [], []
    for r in sel:
        p = fetch(URL.format(r["doc"]), d / f"{r['doc']}.html", delay=1.5)
        lines = parse(p)
        w = sum(len(l.split()) for l in lines)
        tag = f"{r['doc']} ({r['lat'][:40]}; {r['date']}; {w})"
        (chron if r["doc"] in CHRON else rel).extend(lines)
        (used_c if r["doc"] in CHRON else used_r).append(tag)
    base = ("Histdict corpus HTML, Middle Bulgarian orthography (incl. Tarnovo school), unnormalised MS transcriptions; page numbers, headings, row numbers, "
            "note markers/endnotes removed; '|' line-break markers removed (word parts joined); private-use-area font glyphs (mostly diacritics, ~4% of chars) removed; (expansions) unwrapped. Docs (id; date; words): ")
    lic = "Not stated (Sofia University research corpus, public web access)"
    emit("chu", "histdict_mbg_chronicles", "Middle Bulgarian (Church Slavonic)", "Histdict: Manasses Chronicle (Middle Bulgarian translation, Vat. slav. 2) + Trojan tale",
         "1336-1345", "chronicle", "https://histdict.uni-sofia.bg/textcorpus/list", lic, True, base + "; ".join(used_c), "\n".join(chron))
    emit("chu", "histdict_mbg_religious", "Middle Bulgarian (Church Slavonic)", "Histdict: Middle Bulgarian religious texts 13th-15th c. (Euthymius of Tarnovo and school, vitae, encomia, services, synodikon, councils)",
         "13th-15th c.", "religious", "https://histdict.uni-sofia.bg/textcorpus/list", lic, True, base + "; ".join(used_r), "\n".join(rel))
