"""Emit c1400 files from crawled TITUS texts (see titus_crawl.py / titus_parse.py). Usage: titus_emit.py [key ...]"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from titus_parse import parse_text, LIC
from titus_crawl import TEXTS
from c1400common import emit
import re

CFG = {  # key: iso3, slug, language, work, date, genre, keep-prefixes, sizes, prose
    "buzuk": ("sqi", "buzuku_meshari", "Old Albanian (Gheg)", "Gjon Buzuku, Meshari (Missal), TITUS ed. W. Hock (preliminary)", "1555", "religious", ["bual"], ("16",), True),
    "bogda": ("sqi", "bogdani_cuneus", "Old Albanian (Gheg)", "Pjetër Bogdani, Cuneus Prophetarum (Albanian text only)", "1685", "religious", ["bual"], ("16",), True),
    "matra": ("sqi", "matranga", "Old Albanian (Arbëresh/Tosk, Sicily)", "Luca Matranga, E mbsuame e krështerë (original orthography only; modern transcription column dropped)", "1592", "religious", ["bual"], ("16",), False),
    "freis": ("slv", "freising", "Old Slovene", "Freising Manuscripts (Brižinski spomeniki), TITUS", "c.1000", "religious", ["oesv"], ("16",), True),
    "mazvk": ("olt", "mazvydas", "Old Lithuanian", "Martynas Mažvydas, Catechismusa prasty szadei (1547), TITUS", "1547", "religious", ["bpal"], ("16",), True),
    "dauks": ("olt", "dauksa_kat", "Old Lithuanian", "Mikalojus Daukša, Kathechismas (1595), TITUS", "1595", "religious", ["baal"], ("12", "16"), True),
    "herac": ("axm", "heraci_fevers", "Middle Armenian", "Mxitʿar Heracʿi, Consolation of Fevers (J̌ermancʿ mxitʿarutʿiwn), TITUS", "composed 1184", "medical", ["hyar"], ("16",), True),
    "frik": ("axm", "frik_diwan", "Middle Armenian", "Frik, Diwan (poems), TITUS", "13th-14th c.", "verse", ["hyar"], ("16",), False),
    "vepx": ("kat", "rustaveli_vepx", "Middle Georgian", "Shota Rustaveli, Vepxistqaosani (The Knight in the Panther's Skin), TITUS", "late 12th / early 13th c.", "verse", ["mxmg"], ("16",), False),
    "kcx1": ("oge", "kartlis_cx1", "Old Georgian", "Kartlis Cxovreba vol. I (ed. Qauxčišvili 1955), TITUS", "11th-13th c. compositions", "chronicle", ["mxag"], ("16",), True),
    "kcx2": ("kat", "kartlis_cx2", "Middle Georgian", "Kartlis Cxovreba vol. II (13th-14th c. chronicles), TITUS", "13th-14th c.", "chronicle", ["mxmg"], ("16",), True),
    "bunda": ("pal", "bundahisn", "Middle Persian (Pahlavi, transcription)", "Bundahišn, TITUS (Latin phonemic transcription)", "9th c. composition", "religious", ["miphts"], ("16",), True),
    "dadde": ("pal", "dadestan_i_denig", "Middle Persian (Pahlavi, transcription)", "Dādestān ī dēnīg (Manuščihr), TITUS (Latin phonemic transcription)", "9th c. composition", "religious", ["miphts"], ("16",), True),
    "mx": ("pal", "menog_i_xrad", "Middle Persian (Pahlavi, transcription)", "Mēnōg ī xrad, TITUS (Latin phonemic transcription)", "6th-9th c. composition", "religious", ["miphts"], ("16",), True),
    "pahlr": ("pal", "pahlavi_rivayat", "Middle Persian (Pahlavi, transcription)", "Pahlavi Rivāyat accompanying the Dādestān ī dēnīg, TITUS (Latin phonemic transcription)", "9th-10th c. composition", "religious", ["miphts"], ("16",), True),
    "arda": ("pal", "arda_wiraz", "Middle Persian (Pahlavi, transcription)", "Ardā Wirāz-nāmag, TITUS (Latin phonemic transcription)", "9th-10th c. composition", "religious", ["miphts"], ("16",), True),
    "wp": ("olt", "wolfenbuttel_postilla", "Old Lithuanian", "Wolfenbüttel Postilla (manuscript), TITUS diplomatic edition", "1573", "religious", ["baal", "bpal", "lit"], ("16",), True),
}

if __name__ == "__main__":
    for k in (sys.argv[1:] or list(CFG)):
        iso3, slug, lang, work, date, genre, keep, sizes, prose = CFG[k]
        txt, npages = parse_text(k, keep, sizes, prose=prose)
        txt = "\n".join(l for l in txt.split("\n") if "Copyright TITUS" not in l and "part of the TITUS edition" not in l)
        txt = re.sub(r"(?m)(^| )-(om|ōm|um)\b", " ", txt)   # ordinal suffix left after stripping question numbers (e.g. '12-om')
        if iso3 == "pal":   # editorial sigla: *emendation, +restoration, [supplied], (optional letters), (?) doubt marks
            txt = txt.replace("(?)", " ")
            txt = re.sub(r"(?<![^\s\[(])[*+]+", "", txt)
            txt = re.sub(r"[\[\]()]", "", txt)
        if len(txt.split()) < 200:
            print("TOO SMALL / wrong class?", k, len(txt.split())); continue
        notes = (f"TITUS HTML ({npages} parts) parsed by span language class: kept {'/'.join(keep)}* spans at body size "
                 f"({'/'.join(sizes)}); dropped chapter/page/folio/line markers, other-language spans (Latin/Italian/German "
                 "glosses and rubrics), headings and TITUS notes; line-end hyphens joined" + ("; lines merged into paragraphs." if prose else "; verse lines kept.")
                 + ("; Pahlavi editorial sigla (*, +, (?)) removed and [ ] / ( ) supplements unwrapped (content kept)." if iso3 == "pal" else ""))
        emit(iso3, slug, lang, work, date, genre, TEXTS[k], LIC, True, notes, txt)
