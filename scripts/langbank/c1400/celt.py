"""CELT (UCC) Early Modern Irish medical/astronomical texts -> c1400 files (private: CELT restricted availability).
Body after 'Corpus of Electronic Texts Edition' marker; each <p> one line; headings, page numbers, note refs dropped;
English paragraphs (intro, notes, translations) dropped by function-word share; Latin lines/sentences dropped."""
import sys, pathlib, re, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, strip_latin_sentences
import lxml.html

EN = set(("the of and which that with this from are was were be by his as for not but have it its these those they their there or when also into than should "
          "at been has had made would who whom them he she we you our one all more other such only some any about after before being did does here how may "
          "most much must same to upon see ed mss manuscript text translation edition irish english where while thus under over between first second".split()))
SRC = {
    "G600005": ("materia_medica", "Tadhg Ó Cuinn, An Irish Materia Medica (1415), ed. Hayden/Nic Dhonnchadha, CELT G600005", "1415", "herbal"),
    "G600009D": ("regimen_slainte", "Regimen na Sláinte (Irish translation of Magninus Mediolanensis, Regimen sanitatis), ed. Ó Ceithearnaigh, CELT G600009D", "15th c.", "medical"),
    "G600008": ("rosa_anglica", "Rosa Anglica (Irish version of John of Gaddesden), ed. W. Wulff 1929, CELT G600008", "15th c. (MS)", "medical"),
    "G600030": ("astronomical_tract", "An Irish Astronomical Tract (from Messahala, De scientia motus orbis), ed. M. Power 1914, CELT G600030", "14th-15th c.", "astro"),
}


ANCHORS = {  # (start of edited text, end) located by inspecting the CELT headings
    "G600005": ("An Irish Materia Medica", None),
    "G600009D": ("An céd-phairteagal", None),
    "G600008": ("Sicut dicit Galienus", None),
    "G600030": ("An Irish Astronomical Tract.", "Appendix 1"),
}


def en_share(t):
    toks = re.findall(r"[a-zA-Z']+", t.lower())
    return (sum(w in EN for w in toks) / len(toks), len(toks)) if toks else (0, 0)


if __name__ == "__main__":
    d = rawdir("celt")
    for g in sys.argv[1:] or SRC:
        slug, work, date, genre = SRC[g]
        p = fetch(f"https://celt.ucc.ie/published/{g}.html", d / f"{g}.html", delay=3.0)
        s = p.read_bytes().decode("utf-8", errors="replace")
        i = s.find("Corpus of Electronic Texts Edition: G")
        a_re, e_re = ANCHORS[g]
        heads = [(m.start(), html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()) for m in re.finditer(r"<h2[^>]*>(.*?)</h2>", s, re.S) if m.start() > i]
        a = next(pos for pos, t in heads if t.startswith(a_re))
        e = next((pos for pos, t in heads if e_re and pos > a and t.startswith(e_re)), len(s))
        doc = lxml.html.fromstring(s[a:e])
        for el in doc.xpath("//sup | //small | //h1 | //h2 | //h3 | //h4 | //h5 | //ul | //ol | //table | //script"):
            el.drop_tree()
        out, n_en, n_la = [], 0, 0
        for para in doc.iter("p"):
            t = re.sub(r"\s+", " ", para.text_content()).strip()
            t = re.sub(r"\[[^\]]{0,12}\]", "", t)                  # [p. x], [fol.] markers
            t = re.sub(r"\{ms folio [^}]*\}", "", t).replace("]", "")  # folio markers (may sit inside words), ']' line markers
            t = re.sub(r"(?<!\w)\d+(?!\w)", " ", t)
            t = re.sub(r"\s+", " ", t).strip().lstrip(".,;: ")
            if not re.search(r"[^\W\d_]{2,}", t):
                continue
            sh, n = en_share(t)
            if (n >= 4 and sh > 0.12) or (n < 4 and sh > 0.3):
                n_en += 1; continue
            if is_latin(t, 0.5, 3):
                n_la += 1; continue
            if len(t.split()) > 10:
                t, k = strip_latin_sentences(t, 0.5, 4); n_la += k
            if t:
                out.append(t)
        notes = (f"CELT HTML body from the start of the edited text (editor's introduction, witness lists, appendix translations excluded by position); headings (incl. Latin incipit headings), page numbers, note refs, witness lists dropped; {n_en} English paragraphs "
                 f"(introduction, notes, translations) and {n_la} Latin paragraphs/sentences dropped; Latin technical terms and short quotations inside Irish sentences remain. "
                 "Editorial expansions (italics) kept as plain text.")
        emit("ghc", slug, "Early Modern Irish (Classical Gaelic)", work, date, genre, f"https://celt.ucc.ie/published/{g}.html",
             "CELT: restricted, available with prior consent for academic research/teaching only", True, notes, "\n".join(out))
