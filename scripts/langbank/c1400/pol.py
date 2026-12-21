"""Korpus tekstów staropolskich (IJP PAN, KorpusStp.zip, TEI.2, cp1250) -> c1400_pol_{work}.txt, one file per major work.
Kept: body text, <corr> content (editor's correction), <add> (MS additions), <q>/<quote>, <argument> (psalm summaries in Polish).
Dropped: header, <head> headings (often Latin), <supplied> (editorial additions), <gap>, pb/cb/lb markers, '*' emendation marks,
Latin lines/sentences (vocabulary heuristic). Newline at verse (div3), verse line (l), page/column and div boundaries."""
import sys, pathlib, re, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, strip_latin_sentences

URL = "https://ijppan.pl/wp-content/uploads/2018/10/KorpusStp.zip"
LIC = "© IJP PAN (Instytut Języka Polskiego PAN); freely downloadable for research; no explicit open licence"
WORKS = [  # slug, files, work, date, genre
    ("biblia_zofii", ["BZ3w.xml"], "Biblia królowej Zofii (Biblia szaroszpatacka)", "1453-1455", "bible"),
    ("rozmyslanie", ["Rozm2u.xml"], "Rozmyślanie przemyskie (Life of Christ meditation)", "c.1500", "religious"),
    ("psalt_florianski", ["Fl3win.xml"], "Psałterz floriański (Polish text)", "late 14th - 15th c.", "bible"),
    ("psalt_pulawski", ["Pul3w.xml"], "Psałterz puławski (TEI title 'Harmonia ewangeliczna' is a mislabel; content = psalter)", "2nd half 15th c.", "bible"),
    ("swietoslaw", ["Sul3w.xml"], "Kodeks Świętosławów (Polish translation of Casimir the Great's statutes)", "2nd half 15th c.", "law"),
    ("ortyle_maciejowski", ["OrtMac3w.xml"], "Ortyle magdeburskie (Maciejowski MS)", "1455-1460", "law"),
    ("ortyle_ossol", ["OrtOssol3w.xml"], "Ortyle magdeburskie (Ossolineum MS)", "1455-1460", "law"),
    ("dzialynski", ["dzial3w.xml"], "Kodeks Działyńskich I (statutes)", "1460-1470", "law"),
    ("piesni", ["piesni3w.xml"], "Pieśni (medieval Polish religious songs/verse, incl. Legenda o św. Aleksym)", "15th c.", "verse"),
    ("modlitwy_waclawa", ["MW3w.xml"], "Modlitwy Wacława (prayer book)", "c.1482", "religious"),
    ("kazania_gnieznienskie", ["Gn3w.xml"], "Kazania gnieźnieńskie (sermons)", "after 1409", "religious"),
    ("minor_religious", ["Naw3w.xml", "EwZam3w.xml", "R_XXII_230û3183w.xml", "Ksw3w.xml", "blaz3w.xml"],
     "Minor religious texts: Modlitewnik Nawojki, Harmonia ewangeliczna (Zamoyski), Mt 5:12 + All Saints sermon, Kazania świętokrzyskie, Żywot św. Błażeja",
     "14th-15th c.", "religious"),
]


def parse(raw):
    s = raw.decode("cp1250", errors="replace")
    s = s[re.search(r"<text[\s>]", s).start():]
    s = re.sub(r"<!--.*?-->", " ", s, flags=re.S)
    for tag in ("head", "supplied", "gap", "note", "foreign"):
        s = re.sub(rf"<{tag}\b[^>]*/>", " ", s)
        s = re.sub(rf"<{tag}\b[^>]*>.*?</{tag}>", " " if tag != "supplied" else "", s, flags=re.S)
    s = re.sub(r"<(?:div\d|pb|cb|l|argument)\b[^>]*>", "\n", s)
    s = re.sub(r"</(?:div\d|l|argument)>", "\n", s)
    s = re.sub(r"<lb\b[^>]*/?>", " ", s)
    s = re.sub(r"<[^>]+>", "", s)           # corr, sic, add, q, quote wrappers -> content
    s = html.unescape(s).replace("*", "")
    out, nlat = [], 0
    for ln in s.split("\n"):
        ln = re.sub(r"\s+", " ", ln).strip()
        if not ln:
            continue
        if is_latin(ln, 0.45, 3):
            nlat += 1; continue
        ln, nd = strip_latin_sentences(ln)
        nlat += nd
        if ln.strip():
            out.append(ln)
    return "\n".join(out), nlat


d = rawdir("korpusstp")
z = fetch(URL, d / "KorpusStp.zip")
import zipfile
zf = zipfile.ZipFile(z)
names = {pathlib.PurePosixPath(n).name: n for n in zf.namelist()}
for slug, files, work, date, genre in WORKS:
    parts, nl = [], 0
    for f in files:
        t, n = parse(zf.read(names[f]))
        parts.append(t); nl += n
    notes = ("Normalised transcription (modernised spelling, not diplomatic) from the IJP PAN TEI files " + ", ".join(files) +
             ". Kept editor's <corr> readings and MS <add> additions; dropped <head> headings, <supplied> editorial insertions, gaps, "
             f"page/line markers and '*' emendation marks. {nl} Latin lines/sentences dropped (vocabulary heuristic).")
    emit("pol", slug, "Old Polish", work, date, genre, URL, LIC, True, notes, "\n".join(parts))
