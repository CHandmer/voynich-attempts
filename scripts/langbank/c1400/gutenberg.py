"""Project Gutenberg editions -> c1400 files (Forme of Cury + Ancient Cookery 1381; Libro della cucina sec. XIV; Tucher Baumeisterbuch).
Line ranges chosen by inspection; editor's prefaces, footnote blocks ([n] ...), glossaries, indices, annotations removed;
inline note markers and editorial [..] insertions removed; paragraphs = blank-line blocks."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin

PG = "https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt"


def paras(lines):
    out, cur = [], []
    for l in lines + [""]:
        if l.strip():
            cur.append(l.strip())
        elif cur:
            out.append(cur); cur = []
    return out


def forme(lines):
    keep = lines[1069:3822] + lines[3845:4896]
    out = []
    for p in paras(keep):
        if re.match(r"^\[\d+\]", p[0]):        # footnote block
            continue
        t = " ".join(p)
        if re.search(r"\. \. \. ", t):           # table of contents
            continue
        t = re.sub(r"\[\d+\]", "", t)
        t = re.sub(r"_[^_]*_", "", t) if t.startswith("_") else t.replace("_", "")
        t = re.sub(r"(^|\s)[IVXLC]+\.(\s|$)", " ", t)
        t = re.sub(r"\s+", " ", t).strip(" .")
        if not t or is_latin(t, 0.5, 3) or t.startswith("EXPLICIT"):
            continue
        out.append(t)
    return "\n".join(out)


def cucina(lines):
    keep = lines[1158:2785]
    out = []
    for p in paras(keep):
        t = " ".join(p)
        t = re.sub(r"\[\d+\]", "", t).replace("=", "").replace("_", "")
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            out.append(t)
    return "\n".join(out)


def tucher(lines):
    keep = lines[1171:1201] + lines[2105:14237]
    out = []
    for p in paras(keep):
        t = " ".join(p)
        t = re.sub(r"\[[0-9ivxlcdmj]+\^[ab]\]", " ", t)        # page markers
        t = re.sub(r"\[[^\]]*\]", " ", t)                        # editorial insertions/dates
        t = t.replace("=", "").replace("~", "")
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            out.append(t)
    return "\n".join(out)


SRC = [
    (8102, "enm", "forme_of_cury", "Middle English", "The Forme of Cury (Richard II's cooks, c.1390) + 'Ancient Cookery A.D. 1381' (Pegge 1780 ed.)",
     "c.1381-1390", "recipe", "Public domain (Project Gutenberg)", forme,
     "Recipe text only: Pegge's preface, footnote blocks, note markers, table of contents, Latin rubrics, memorandum and glossary removed; recipe titles kept (upper case), roman recipe numbers removed."),
    (33954, "ita", "libro_cucina", "Tuscan (Old Italian)", "Il libro della cucina del sec. XIV (ed. F. Zambrini 1863)", "14th c.", "recipe",
     "Public domain in USA (Project Gutenberg)", cucina,
     "Recipe text only (Libro della cocina proper); Zambrini's preface (incl. quoted other texts), errata, annotations and glossary removed; note markers removed; recipe headings kept."),
    (48689, "gmh", "tucher_baumeisterbuch", "Early New High German, East Franconian (Nuremberg)", "Endres Tuchers Baumeisterbuch der Stadt Nürnberg (ed. M. Lexer 1862)",
     "1464-1475", "other", "Public domain (Project Gutenberg)", tucher,
     "Main text only: Lexer's introduction, the tabular church calendar (kolender), topographical notes, registers, word index and page notes removed; Fewerpüchel (fire-fighting ordinance) included; folio markers and editorial [..] insertions removed; proofread transcription with original spelling."),
]

if __name__ == "__main__":
    d = rawdir("gutenberg")
    for n, iso3, slug, lang, work, date, genre, lic, fn, notes in SRC:
        p = fetch(PG.format(n=n), d / f"pg{n}.txt")
        lines = p.read_text(encoding="utf-8").splitlines()
        emit(iso3, slug, lang, work, date, genre, f"https://www.gutenberg.org/ebooks/{n}", lic, False, notes, fn(lines))
