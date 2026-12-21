"""Wikisource texts via the MediaWiki API (wikitext) -> Reynke de Vos (gml), Tregear Homilies (cor).
Raw API JSON cached in raw/extra/wikisource/. Sequential requests, 1 s apart."""
import sys, pathlib, re, json, time, urllib.parse
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, cap_units

D = rawdir("wikisource")
MUL = "https://wikisource.org/w/api.php"


def wikitext_batch(api, titles, tag):
    """fetch wikitext for titles (<=50 per request) -> dict title->text"""
    out = {}
    for i in range(0, len(titles), 40):
        chunk = titles[i:i + 40]
        q = urllib.parse.urlencode(dict(action="query", prop="revisions", rvprop="content", rvslots="main", format="json",
                                        formatversion="2", redirects="1", titles="|".join(chunk)))
        f = fetch(f"{api}?{q}", D / f"{tag}_batch{i // 40:03d}.json", delay=1.0)
        d = json.loads(f.read_text(encoding="utf-8"))
        norm = {n["to"]: n["from"] for n in d["query"].get("normalized", [])}
        for p in d["query"]["pages"]:
            if "revisions" in p:
                out[norm.get(p["title"], p["title"])] = p["revisions"][0]["slots"]["main"]["content"]
    return out


def strip_wiki(w):
    w = re.sub(r"<!--.*?-->", "", w, flags=re.S)
    w = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", "", w, flags=re.S)
    for _ in range(3):
        w = re.sub(r"\{\{[^{}]*\}\}", "", w)
    w = re.sub(r"\[\[(?:Category|Kategorie|Kategorii|Categoria):[^\]]*\]\]", "", w)
    w = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", w)
    w = re.sub(r"'{2,}", "", w)
    return w


def reynke():
    toc = fetch(f"{MUL}?action=parse&page=Reynke_de_Vos&prop=wikitext&format=json&formatversion=2", D / "reynke_toc.json")
    tw = json.loads(toc.read_text(encoding="utf-8"))["parse"]["wikitext"]
    titles = re.findall(r"\[\[(Reynke de Vos/[^|\]]+)", tw)
    pages = wikitext_batch(MUL, titles, "reynke")
    units, nrub = [], 0
    for t in titles:
        w = pages.get(t)
        if w is None:
            print("missing", t); continue
        w = strip_wiki(w)
        lines, after_head, in_poem = [], False, False
        for ln in w.splitlines():
            s = ln.strip()
            if s.startswith("<poem"): in_poem = True; after_head = False; continue
            if s.startswith("</poem"): in_poem = False; continue
            if re.match(r"^=+.*=+$", s):
                after_head = True; continue          # headings (book/chapter titles)
            if not s: continue
            if after_head and not in_poem:
                nrub += 1; after_head = False; continue   # chapter rubric (summary line printed under the heading)
            s = re.sub(r"<[^>]+>", "", s)
            lines.append(s)
        units.append((t.split("/", 1)[1], "\n".join(lines)))
    text, used = cap_units(units)
    emit("gml", "reynke-wikisource", "Middle Low German", "Reynke de Vos (Lubeck print 1498), Wikisource transcription",
         "historical", "verse", "https://wikisource.org/wiki/Reynke_de_Vos",
         "public domain text; Wikisource transcription CC BY-SA", False,
         f"{len(used)} subpages (prefaces, 4 books, verse + prose glosses) via MediaWiki API. Dropped templates, headings, "
         f"{nrub} chapter rubrics (summary lines under chapter headings). Transcription marked 'unkorrigiert' (not proofread). "
         "Overlap: the ReN sample (gml_ren) includes ~2.2k words of the same print (Lüb._Reynke_1498).", text)


def tregear():
    f = fetch(f"{MUL}?action=parse&page=Homelyes_XIII_in_Cornysche&prop=wikitext&format=json&formatversion=2&redirects=1",
              D / "tregear_toc.json")
    w = json.loads(f.read_text(encoding="utf-8"))["parse"]["wikitext"]
    w = w[w.index("[HOMILY 1]"):]
    w = w.split("NOTES IN CORNISH IN THE MARGINS", 1)[0]
    w = strip_wiki(w).replace("<br>", "\n")
    units, cur, name, nlat = [], [], "HOMILY 1", 0
    for ln in w.splitlines():
        s = ln.strip()
        m = re.fullmatch(r"\[(HOMILY \d+)\]", s)
        if m:
            if cur: units.append((name, "\n".join(cur)))
            cur, name = [], m.group(1); continue
        if not s or re.fullmatch(r"\d+\s*a?", s):          # page numbers of the MS
            continue
        if not re.search(r"[a-z]", s):                      # all-caps running titles (Latin page headings)
            nlat += len(s.split()); continue
        s = re.sub(r"\[(\w{1,2})\]", r"\1", s)              # one/two-letter conjectures: keep letters
        s = re.sub(r"\[[^\]]*\]", " ", s)                   # compiler notes ([sic], [possible omission ...])
        s = s.replace("(", "").replace(")", "")
        s = re.sub(r"\.{3,}", " ", s)
        toks, out = s.split(), []
        for tk in toks:
            core = re.sub(r"[^\w]", "", tk)
            if len(core) >= 2 and core.isupper() and not core.isdigit():
                nlat += 1; continue                         # Latin quotations are printed in capitals
            out.append(tk)
        s = re.sub(r"\s+", " ", " ".join(out)).strip()
        s = re.sub(r"^[.,;:\s]+", "", s)
        if re.search(r"\w", s): cur.append(s)
    if cur: units.append((name, "\n".join(cur)))
    text, used = cap_units(units)
    emit("cor", "tregear", "Middle Cornish", "Tregear Homilies (Homelyes XIII in Cornysche), Wikisource transcription after Bice 1969",
         "historical", "religious", "https://wikisource.org/wiki/Homelyes_XIII_in_Cornysche",
         "Wikisource CC BY-SA (text c.1555-60 public domain; transcription follows Bice 1969/1994)", False,
         f"13 homilies; dropped the transcriber's introduction and contents, MS page numbers, all-caps page headings, "
         f"{nlat} all-caps tokens (Latin quotations/headings), compiler's [notes], round brackets (content kept), the "
         "closing Latin passage and the marginal-notes appendix. Residual: Latin quoted in lower case and English loanwords "
         "(heavy in this text) remain.", text)


if __name__ == "__main__":
    reynke(); tregear()
