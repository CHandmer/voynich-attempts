"""IRIS (Ca' Foscari) Venetian editions -> c1400 files.
gregorio: Maestro Gregorio, Libro de conservar sanitate (ed. Tomasin?) Venetian text pp.75-114.
tomasin15: L. Tomasin, Quindici testi veneziani 1300-1310, edition pages 15-32 (diplomatic-interpretative).
Abbreviation expansions in () kept without brackets; folio markers, line markers, footnotes, page headers, note numbers, roman-numeral
amounts and Latin lines dropped; editor's Italian headers dropped heuristically."""
import sys, pathlib, re, subprocess
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, join_hyphens

URLS = {"gregorio": "https://iris.unive.it/bitstream/10278/3725/1/Libro%20de%20conservar%20sanitate.pdf",
        "tomasin15": "https://iris.unive.it/bitstream/10278/38236/1/Quindici%20testi%20veneziani.pdf"}
ROMAN = re.compile(r"^(?:[ivxlcdm]*j[c]?|[ivxlcdm]*x[ivxlcdm]*|cc+|ccc[ivxl]*|dc+[ivxl]*|mm+l?|cl|xl|lx+[ivxj]*|d|m)[.,;:]*$")
MODERN_IT = set("della delle dello degli nella nelle nel il gli sembra datazione predelli cfr. cfr ed. testo dicembre gennaio documento lettura "
                "dialetto confermata registro carta segnatura dell’ dall’ c. mano edizione anno essere riferimento questo forse quindi".split())


def pages(pdf, a, b):
    out = []
    for p in range(a, b + 1):
        t = subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(pdf), "-"], capture_output=True, text=True).stdout
        lines = t.replace("\f", "").splitlines()
        body = []
        for l in lines:
            if re.fullmatch(r"\s+\d{1,3}\s*", l) and body:      # footnote block starts with lone indented number
                break
            body.append(l)
        out.append(body)
    return out


def clean(l):
    l = l.replace("­", "").replace("‌", "")
    l = re.sub(r"\[\d+[rv]\]", " ", l)
    l = re.sub(r"/\d+/", " ", l).replace(" / ", " ").replace("/", " ")
    l = re.sub(r"[()〈〉⟨⟩\u2329\u232a\[\]¶÷*]", "", l)
    l = re.sub(r"(?<=[^\W\d_])\d+", "", l)                    # glued note numbers
    l = re.sub(r"(?<!\w)\d+(?!\w)", " ", l)
    l = " ".join(t for t in l.split() if not ROMAN.match(t))
    return re.sub(r"\s+", " ", l).strip()


def gregorio(pdf):
    out = []
    for body in pages(pdf, 75, 114):
        for l in body:
            s = l.strip()
            if not s or re.fullmatch(r"—\s*\d+\s*—", s) or s.startswith("GLOSSARIO"):
                continue
            out.append(clean(s))
    return out


def tomasin(pdf):
    out, skip = [], False
    for body in pages(pdf, 15, 32):
        for l in body:
            s = l.strip()
            if not s or s == "Lorenzo Tomasin" or re.fullmatch(r"\d+\.?", s):
                continue
            if s.startswith("Nr."):
                skip = True; continue
            if skip:
                if s.startswith("[") or s.count("(") >= 2:
                    skip = False
                else:
                    continue
            toks = [t.lower().strip(",.;:«»") for t in s.split()]
            if s.count("(") == 0 and sum(t in MODERN_IT for t in toks) >= 2:
                continue
            out.append(clean(s))
    return out


if __name__ == "__main__":
    d = rawdir("iris")
    for key in sys.argv[1:] or URLS:
        pdf = fetch(URLS[key], d / f"{key}.pdf")
        lines = gregorio(pdf) if key == "gregorio" else tomasin(pdf)
        lines = join_hyphens([l for l in lines if l], marks=("-",))
        nl = sum(is_latin(l, 0.5, 3) for l in lines)
        lines = [l for l in lines if not is_latin(l, 0.5, 3)]
        text = "\n".join(lines)
        if key == "gregorio":
            emit("vec", "gregorio_conservar_sanitate", "Old Venetian", "Maestro Gregorio, Libro de conservar sanitate (Venetian volgarizzamento, ed. Ca' Foscari/Bononia UP 2010)",
                 "14th c.", "medical", URLS[key], "(c) 2010 Bononia University Press; open deposit on IRIS, no reuse licence", True,
                 f"Edition text pp.75-114 only (intro and glossary dropped); abbreviation expansions kept without (); folio markers, page headers, footnotes "
                 f"and note numbers dropped; line-break hyphens joined; {nl} Latin lines dropped. Paragraphs not reconstructed (one PDF line per line).", text)
        else:
            emit("vec", "tomasin_quindici_testi", "Old Venetian", "L. Tomasin, Quindici testi veneziani 1300-1310 (documents from Crete/Levant)",
                 "1300-1310", "letters", URLS[key], "Open deposit on IRIS; publisher copyright; no reuse licence", True,
                 f"Edition pages 15-32; editor's Italian document headers dropped heuristically (some Italian residue possible); expansions kept; "
                 f"line markers, folio markers, footnotes, roman-numeral amounts dropped; {nl} Latin lines dropped. Mixed documents (depositions, damage lists).", text)
