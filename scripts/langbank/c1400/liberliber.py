"""Liber Liber e-texts -> c1400 files. Masuccio (ODT, Settembrini 1874): text from 'NOVELLINO' heading on, footnotes and headings dropped.
Cennini (PDF, Milanesi 1859): pp.51-303, chapter numbers/rubrics, page numbers, footnotes, upper-case headings dropped."""
import sys, pathlib, re, subprocess, zipfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, join_hyphens
import lxml.etree as ET

T = "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"
MAS = "https://www.liberliber.eu/mediateca/libri/m/masuccio_salernitano/il_novellino/odt/masuccio_il_novellino.odt"
CEN = "https://www.liberliber.eu/mediateca/libri/c/cennini/il_libro_dell_arte/pdf/cennini_il_libro_dell_arte.pdf"
LIC = "CC BY-NC-SA 4.0 (Liber Liber)"


def masuccio(path):
    x = ET.fromstring(zipfile.ZipFile(path).read("content.xml"))
    for n in list(x.iter(T + "note")):
        n.getparent().remove(n) if n.tail is None else (setattr(n.getprevious() if n.getprevious() is not None else n.getparent(), "tail" if n.getprevious() is not None else "text",
            ((n.getprevious().tail if n.getprevious() is not None else n.getparent().text) or "") + n.tail), n.getparent().remove(n))
    out, started = [], False
    for el in x.iter(T + "p", T + "h"):
        t = re.sub(r"\s+", " ", "".join(el.itertext())).strip()
        if not t:
            continue
        if el.tag == T + "h":
            if t == "NOVELLINO":
                started = True
            continue
        if not started or "Footnote" in (el.get(T + "style-name") or ""):
            continue
        letters = [c for c in t if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) > 0.7 * len(letters):
            continue
        out.append(t)
    return out


def cennini(path):
    out, nl = [], 0
    for p in range(51, 304):
        lines = [l.strip() for l in subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), str(path), "-"], capture_output=True, text=True).stdout.splitlines()]
        lines = [l for l in lines if l]
        if lines and re.fullmatch(r"\d+", lines[-1]):
            lines = lines[:-1]
        cut = next((i for i, l in enumerate(lines) if re.fullmatch(r"\d+", l)), None)
        if cut is not None:
            lines = lines[:cut]
        rub = False
        for l in lines:
            if re.match(r"^CAPITOLO [IVXLC]+\.?\s*$", l):
                rub = True; continue
            if rub:
                if l.endswith("."):
                    rub = False
                continue
            letters = [c for c in l if c.isalpha()]
            if letters and sum(c.isupper() for c in letters) > 0.7 * len(letters):
                continue
            out.append(l)
    return out


if __name__ == "__main__":
    d = rawdir("liberliber")
    m = masuccio(fetch(MAS, d / "masuccio.odt"))
    m = [re.sub(r"(?<=[^\W\d_])\d+", "", l) for l in m]
    m = [re.sub(r"(?<![\w])1(?=[’'])", "l", l).replace("‘1 ", "’l ") for l in m]     # e-text typo: digit 1 for l'
    m = [re.sub(r"(?<!\w)\d+(?!\w)", " ", l) for l in m]
    emit("nap", "masuccio_novellino", "Neapolitan-coloured literary Italian (15th c.)", "Masuccio Salernitano, Il Novellino (1476), ed. L. Settembrini 1874",
         "c.1450-1476", "literary", MAS, LIC, True,
         "Settembrini's 'antica lezione' (lightly normalised); his introduction, tables, headings and footnotes dropped; novella arguments, dedications and prologues kept. "
         "Literary koine with Neapolitan features, not pure dialect. E-text '1’' typos for 'l’' corrected.", "\n".join(m))
    c = cennini(fetch(CEN, d / "cennini.pdf"))
    c = [re.sub(r"(?<=[^\W\d_.,;:)])\d+", "", l) for l in c]
    c = [re.sub(r"(?<!\w)\d+(?!\w)", " ", l).strip() for l in c]
    c = join_hyphens([l for l in c if l], marks=("-",))
    nl = sum(is_latin(l, 0.5, 3) for l in c)
    c = [l for l in c if not is_latin(l, 0.5, 3)]
    emit("ita", "cennini_libro_arte", "Tuscan (Old Italian)", "Cennino Cennini, Il libro dell'arte (c.1400; MS dated 1437), ed. G. & C. Milanesi 1859",
         "c.1400", "recipe", CEN, LIC, True,
         f"Treatise text pp.51-303 only (Milanesi prefaces, glossary 'Tavola', index dropped); chapter numbers and rubrics, page numbers, footnotes and note refs dropped; "
         f"lightly modernised spelling (accents, punctuation); {nl} Latin lines dropped. PDF line breaks kept (not paragraph-joined).", "\n".join(c))
