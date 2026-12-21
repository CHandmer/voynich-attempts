"""HistCorp plain-text packages (Uppsala, Zenodo): Fornsvenska textbanken subset (Old Swedish) and ReM (Middle High German)
-> c1400 files. Header lines (#) dropped; [n] paragraph numbers, roman/ordinal chapter numbers and chapter-list headings
dropped; '=' line-break joins removed; [..] editorial restorations kept without brackets; Latin lines/sentences dropped."""
import sys, pathlib, re, zipfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, strip_latin_sentences

FSV_URL = "https://zenodo.org/records/10017247/files/swedish-fornsvenska-txt.zip?download=1"
REM_URL = "https://zenodo.org/records/10013189/files/german-ReM-txt.zip?download=1"


def body(raw):
    out, nl = [], 0
    for ln in raw.splitlines():
        if ln.startswith("#"):
            continue
        t = ln.strip()
        t = re.sub(r"^\[\d+\]", "", t)
        t = re.sub(r"(?<=\w)=(?=\w)", "", t).replace("=", "")
        t = re.sub(r"\[([^\]]*)\]", r"\1", t)
        t = re.sub(r"(^|\s)\.?[ivxlcdmIVXLCDM]+\.(?=\s|$)", " ", t)
        t = t.replace("�", "").replace("ﬂ", "þ")     # source font artefact: thorn stored as 'fl' ligature
        t = re.sub(r"^[\d*]+\s+", "", t)
        t = re.sub(r"\s+", " ", t).strip()
        if not t or not re.search(r"[^\W\d_]", t):
            continue
        if is_latin(t, 0.5, 3):
            nl += 1; continue
        if len(t.split()) > 12:
            t, nd = strip_latin_sentences(t, 0.5, 4); nl += nd
        if t:
            out.extend(re.split(r"(?<=[.!?])\s+(?=[A-ZÆØÅÄÖÞa-zæøåäöþſ])", t) if len(t.split()) > 200 else [t])
    return "\n".join(out), nl


def meta(raw, key):
    m = re.search(rf"^# {key}: *(.*)$", raw, re.M)
    return m.group(1).strip() if m else ""


FSV = [  # slug, files, work, date, genre
    ("fsv_law", ["1350-MEL"], "Fornsvenska textbanken: Magnus Erikssons landslag (c.1350)", "c.1350", "law"),
    ("fsv_religious", ["1385-AngDikt", "1385-ApG", "1385-HML", "1385-Jart", "1420-Bo", "144x-Barl"],
     "Fornsvenska textbanken: Ängelns diktamen, Apostlagärningarna, Helga manna leverne, Järteckensboken (Cod. Oxenstiernianus, 1385), Bonaventuras betraktelser (1420), Barlaam och Josafat (144x)", "1385-1450", "religious"),
    ("fsv_literary", ["13xx-KarlMagnus", "144x-SVM", "145x-Val", "1450-1457-Proskron", "1480-1510-Did"],
     "Fornsvenska textbanken: Karl Magnus (14th c.), Sju vise mästare, Namnlös och Valentin, Prosaiska krönikan (1450s), Didrik av Bern (1480-1510)", "14th c. - c.1500", "literary"),
    ("fsv_medical_klemming", ["14xx-medical1", "14xx-medical2", "14xx-medical3", "14xx-medical4", "14xx-medical5-6", "14xx-medical10", "15xx-medical7", "15xx-medical8", "15xx-medical11"],
     "Fornsvenska textbanken: Klemming's Läke- och örteböcker (Läkebok 1-8, Nådendals klosterbok, Rålamska samlingen, Månaderna)", "15th c. (some early 16th c.)", "medical"),
]
REM_LAW = ["M338-G1", "M353-G1", "M356-G1", "M352-G1", "M410-G1", "M528-N0"]
REM_LIT = ["M316-G1", "M315-G1", "M322-G1", "M305-G1", "M306-G1", "M331-G1", "M334-G1", "M333-G1", "M406-G1", "M530-N1", "M525-N0"]


def run_fsv(d):
    z = zipfile.ZipFile(fetch(FSV_URL, d / "swedish-fornsvenska-txt.zip"))
    names = {pathlib.PurePosixPath(n).stem: n for n in z.namelist() if n.endswith(".txt")}
    for slug, files, work, date, genre in FSV:
        parts, nl, titles = [], 0, []
        for f in files:
            raw = z.read(names[f]).decode("utf-8", errors="replace")
            t, n = body(raw); parts.append(t); nl += n
            titles.append(f"{f} ({meta(raw, 'title')}, {meta(raw, 'printedDate')})")
        notes = ("Fornsvenska textbanken transcriptions (Lund; original spelling, abbreviations may be expanded) via HistCorp plain text. "
                 f"Files: {'; '.join(titles)}. Dropped paragraph numbers, roman chapter numbers; {nl} Latin lines/sentences dropped. "
                 "Thorn stored as U+FB02 'ﬂ' in MEL/HML/ApG source files mapped back to þ. Lines over 200 words split at sentence ends. Availability note in headers: 'with permission from Mats Thelander and Carin Östman'.")
        if slug == "fsv_law":
            notes += " Kristoffers landslag (144x) excluded: HistCorp file has lost all non-ASCII letters (å, ä, ö, þ)."
        emit("swe", slug, "Old Swedish", work, date, genre, FSV_URL, "CC BY 4.0 (HistCorp/Zenodo)", False, notes, "\n".join(parts))


def run_rem(d):
    z = zipfile.ZipFile(fetch(REM_URL, d / "german-ReM-txt.zip"))
    names = {pathlib.PurePosixPath(n).stem: n for n in z.namelist() if n.endswith(".txt")}
    for slug, files, genre, work in (("rem_14c_law", REM_LAW, "law", "ReM 14th-c. legal texts (Nürnberg Stadtbuch & Urkunden, Würzburg Polizeisätze, Mainz Urkunden, Freisinger Rechtsbuch, Kölner Eidbücher)"),
                                     ("rem_14c_literary", REM_LIT, "literary", "ReM 14th-c. verse and religious prose (Lupold Hornburg, Landgraf Ludwigs Kreuzfahrt, Nikolaus von Straßburg, Elisabeth, Erlösung, Hessische Reimpredigten, Renner, Rappoltsteiner Parzifal, Christine Ebner, Rheinischer Merlin, Speculum humanae salvationis)")):
        parts, nl, titles = [], 0, []
        for f in files:
            raw = z.read(names[f]).decode("utf-8", errors="replace")
            t, n = body(raw); parts.append(t); nl += n
            titles.append(f"{f} ({meta(raw, 'printedDate')}; {meta(raw, 'languageVariety')})")
        notes = ("Lines (whole texts in source) split at sentence ends. ReM (Referenzkorpus Mittelhochdeutsch) diplomatic-near transcriptions via HistCorp plain text, filtered to texts dated "
                 f"c.1297-1350 / '14th century'. Files: {'; '.join(titles)}. '=' line-break joins removed; {nl} Latin lines/sentences dropped.")
        emit("gmh", slug, "Middle High German (late, 14th c.)", work, "c.1300-1350", genre, REM_URL, "CC BY-SA 4.0", False, notes, "\n".join(parts))


if __name__ == "__main__":
    d = rawdir("histcorp")
    run_fsv(d); run_rem(d)
