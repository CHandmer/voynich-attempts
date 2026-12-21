"""archive.org OCR editions (djvu.xml) -> c1400 files. Page ranges chosen by inspecting per-page layout summaries;
body-size type only (footnotes, apparatus, headers dropped by font height); modern-language editorial paragraphs dropped by
marker-word share; Latin lines/sentences dropped. Usage: ocr_sources.py [key ...]"""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from ocrbook import build, modern_share, MODERN_DE
from c1400common import emit

MODERN_DA = set("""og det der ikke hvor hvad hvilket hvilken denne disse findes også have blev været skrevet udgave håndskrift
håndskriftet århundrede århundredes dansk danske oversættelse oversat stykke stykker trykt bogen læsning ligeledes nemlig
kun nogle navnlig sikkert senere ældre ældste formodentlig kjender kjendes""".split())
MODERN_HR = set("""je su da se što koji koja koje bio bila bilo ovaj ova ovo pjesme pjesma pjesnik knjiga rukopis izdanje stoljeća
godine vrlo već jest""".split())


def not_modern(markers, thr):
    def f(t):
        s, n = modern_share(t, markers)
        return not ((n >= 6 and s >= thr) or (3 <= n < 6 and s >= 0.34))
    return f


AI = "https://archive.org/details/"
SRC = {
    "nuernberg": dict(ident="10800625bsb", iso3="gmh", slug="nuernberg_chron",
        language="Early New High German, East Franconian (Nuremberg)",
        work="Die Chroniken der deutschen Städte Bd. 2: Nürnberg 2 (1864): 15th-c. Nuremberg chronicles incl. Erhard Schürstab's war chronicle 1449-50",
        date="15th c. (c.1400-1450s)", genre="chronicle", licence="Public domain (1864; BSB scan via archive.org)", private=False,
        ranges=[(30, 371)], kw=dict(line_filter=not_modern(MODERN_DE, 0.035), drop_line_re=r"Nürnberg's Krieg|Chronik|^[IVX]+\. ")),
    "augsburg": dict(ident=["10800631bsb", "11097661bsb"], iso3="gmh", slug="augsburg_chron",
        language="Early New High German, Swabian (Augsburg)",
        work="Die Chroniken der deutschen Städte Bd. 4-5: Augsburg 1 (chronicles 1368-1406/1447, Erhard Wahraus etc.) and 2 (Burkard Zink, c.1450-1468)",
        date="1368-1468", genre="chronicle", licence="Public domain (1865-66; BSB scans via archive.org)", private=False,
        ranges=[[(60, 400)], [(30, 396)]], kw=dict(line_filter=not_modern(MODERN_DE, 0.035), drop_line_re=r"Chronik|^[IVX]+\. ")),
    "justinger": dict(ident="diebernerchronik00just", iso3="gmh", slug="justinger_bern",
        language="Early New High German, High Alemannic (Bern)",
        work="Conrad Justinger, Berner-Chronik (ed. Studer 1871) incl. the anonymous 'Königshofen-Justinger' Bern chronicle",
        date="c.1420-1430", genre="chronicle", licence="Public domain (1871)", private=False,
        ranges=[(60, 528)], kw=dict(line_filter=not_modern(MODERN_DE, 0.035),
                                     drop_line_re=r"\(Just\. Nr|Cr\. de B\.|^\d+\. ")),
    "gart": dict(ident="mobot31753000814712", iso3="gmh", slug="gart_gesundheit",
        language="Early New High German (Swabian print of Rhine-Franconian original)",
        work="Gart der Gesundheit (Johann Wonnecke von Kaub), Augsburg: Schönsperger 1487 reprint", date="1485/1487",
        genre="herbal", licence="Public domain incunable (MoBot/BHL scan via archive.org)", private=False,
        ranges=[(11, 500)], kw=dict()),
    "lakebocker": dict(ident="LakeochortebockerfranSveriges", iso3="swe", slug="klemming_lakebocker",
        language="Old Swedish", work="Läke- och örte-böcker från Sveriges medeltid (ed. G. E. Klemming 1883-86): ten medical/herbal books incl. Swedish Harpestræng, bloodletting, recipes",
        date="15th c. (MSS c.1400-1500, one early 16th c.)", genre="medical", licence="Public Domain Mark 1.0", private=False,
        ranges=[(12, 505)], kw=dict(subs=[(r"(^| )[H¶](?= )", " ")])),
    "mandeville": dict(ident="mandevillesrejs00loregoog", iso3="dan", slug="mandeville",
        language="Old Danish (gammeldansk)", work="Mandevilles rejse i gammeldansk oversættelse (ed. M. Lorenzen 1882)",
        date="MS c.1459", genre="literary", licence="Public domain (1882)", private=False,
        ranges=[(88, 309)], kw=dict(line_filter=not_modern(MODERN_DA, 0.08))),
    "laesebog": dict(ident="gammeldansklaesebogbran", iso3="dan", slug="laesebog_1380_1500",
        language="Old Danish (gammeldansk)",
        work="Gammeldansk læsebog (ed. C. J. Brandt 1857): pieces from Dronning Margrete's letters (1380s) to end of 15th c. (laws, guild rules, legends, sermons, romances, rhymed chronicle, prayers); Mandeville and medical extracts excluded",
        date="c.1380-1500", genre="religious", licence="Public domain (1857)", private=False,
        ranges=[(100, 138), (146, 305), (312, 344)], kw=dict(line_filter=not_modern(MODERN_DA, 0.08), drop_centred=True)),
    "laesebog_med": dict(ident="gammeldansklaesebogbran", iso3="dan", slug="laesebog_medical",
        language="Old Danish (gammeldansk)",
        work="Gammeldansk læsebog (ed. Brandt 1857): 15th-c. medical extracts (Lægeråd, Rude-Vand, Kvinders Urtegård)",
        date="15th c.", genre="medical", licence="Public domain (1857)", private=False,
        ranges=[(305, 312)], kw=dict(line_filter=not_modern(MODERN_DA, 0.08), drop_centred=True)),
    "sisko": dict(ident="sisko-i-dzore", iso3="hrv", slug="mencetic_drzic",
        language="Old Croatian (Štokavian-Ijekavian, Dubrovnik, with Čakavian features)",
        work="Stari pisci hrvatski 2: Djela Šiška Menčetića i Džore Držića (Ranjina miscellany verse)",
        date="late 15th - early 16th c.", genre="verse", licence="Public domain (1870 edition)", private=False,
        ranges=[(20, 537)], kw=dict(prose=False, drop_centred=True, line_filter=not_modern(MODERN_HR, 0.12))),
    "marulic": dict(ident="staripiscihrvat00umjegoog", iso3="hrv", slug="marulic",
        language="Old Croatian (Čakavian, Split)", work="Stari pisci hrvatski 1: Pjesme Marka Marulića (Judita, Suzana, etc.)",
        date="1501 and after", genre="verse", licence="Public domain (1869 edition; Google scan)", private=False,
        ranges=[(104, 446)], kw=dict(prose=False, drop_centred=True, line_filter=not_modern(MODERN_HR, 0.12))),
    "racki": dict(ident="hrvatski_pisani_zakoni_1890-franjo_racki", iso3="hrv", slug="kastav_statutes",
        language="Old Croatian (Čakavian, Kastav/Veprinac/Trsat)",
        work="Hrvatski pisani zakoni (ed. Rački et al. 1890): Latin-script statutes only (Kastav, Veprinac, Trsat); Cyrillic/Glagolitic-transliterated statutes excluded (OCR garbage)",
        date="1400-1640 (mostly 16th c. text)", genre="law", licence="Public Domain Mark 1.0", private=False,
        ranges=[(272, 299), (310, 319)], kw=dict(line_filter=not_modern(MODERN_HR, 0.12))),
}


def run(key):
    c = SRC[key]
    ids = c["ident"] if isinstance(c["ident"], list) else [c["ident"]]
    rngs = c["ranges"] if isinstance(c["ident"], list) else [c["ranges"]]
    parts, notes_st = [], []
    for ident, r in zip(ids, rngs):
        t, st, bh = build(ident, r, **c["kw"])
        parts.append(t)
        notes_st.append(f"{ident} pages {r}: dropped {st['small']} small-type lines (footnotes/apparatus), {st['header']} running headers, "
                        f"{st['big']} large headings, {st['centred']} centred titles, {st['filtered']} editorial/modern-language lines, "
                        f"{st['latin']} Latin lines/sentences")
    notes = ("archive.org OCR (djvu.xml) with layout filtering by font height and position; " + "; ".join(notes_st) +
             ". Margin/line numbers and note markers stripped, hyphenation joined. Residual OCR errors remain.")
    srcurl = AI + ids[0] + ("".join(" + " + AI + i for i in ids[1:]))
    extra = c.get("extra_notes", "")
    return emit(c["iso3"], c["slug"], c["language"], c["work"], c["date"], c["genre"], srcurl, c["licence"], c["private"],
                notes + (" " + extra if extra else ""), "\n".join(parts))


if __name__ == "__main__":
    for k in (sys.argv[1:] or list(SRC)):
        run(k)
