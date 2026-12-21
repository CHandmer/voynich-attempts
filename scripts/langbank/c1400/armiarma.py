"""Klasikoen Gordailua (armiarma.eus) Basque PDFs -> c1400 files (pdftotext reading order).
Drops cover/licence page, running headers, page numbers, chapter headings/summaries, verse numbers, Latin lines, lacuna markers."""
import sys, pathlib, re, subprocess
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, join_hyphens

BASE = "https://www.armiarma.eus/klasikoak/pdf/{}.pdf"
LIC = "Public domain (Klasikoen Gordailua: 'lan guztiak dominio publikokoak')"

SRC = {
    "leizarraga": ("LeizarragaTesta", (3, 340), "leizarraga_nt", "Joanes Leizarraga, Iesus Krist gure Iaunaren Testamentu Berria (La Rochelle 1571)", "1571", "bible",
                   ["IESUS KRIST GURE IAUNAREN TESTAMENTU BERRIA", "Joanes Leizarraga"],
                   "Klasikoen Gordailua digital text (Josu Lavin), spelling partly modernised (not diplomatic 1571 orthography). Includes Leizarraga's Basque dedication/prefaces; "
                   "dropped chapter headings (KAP.) and summaries, verse numbers, running headers, page numbers, final name lists/glossary/index (pp.341-393). "
                   "Two-column PDF read in reading order; occasional verse order interleaving across columns."),
    "etxepare": ("EtxepareBPrimitiae", (3, 99), "etxepare_primitiae", "Bernard Etxepare, Linguae Vasconum Primitiae (Bordeaux 1545)", "1545", "verse",
                 ["LINGUAE VASCONUM PRIMITIAE", "Bernard Etxepare"],
                 "Klasikoen Gordailua digital text, modernised spelling. Latin title/printer's note dropped; poem titles kept; verse lines."),
    "lazarraga": ("Lazarraga", (3, 99), "lazarraga_ms", "Joan Pérez de Lazarraga, Eskuizkribua (c.1564-1567)", "c.1564-1567", "literary",
                  ["ESKUIZKRIBUA", "Joan Perez de Lazarraga"],
                  "Klasikoen Gordailua transcription of the Lazarraga manuscript; orthography probably regularised. Lacuna markers [...] removed but the opening "
                  "pastoral pages are heavily lacunose, leaving word fragments (contamination)."),
}


def build(key):
    fn, (a, b), slug, work, date, genre, headers, notes = SRC[key]
    d = rawdir("armiarma")
    pdf = fetch(BASE.format(fn), d / f"{fn}.pdf")
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    txt = subprocess.run(["pdftotext", "-f", str(a), "-l", str(min(b, n)), str(pdf), "-"], capture_output=True, text=True).stdout
    out, skip_summary, nl = [], False, 0
    for l in txt.replace("\f", "\n").splitlines():
        l = l.strip()
        if not l:
            out.append(""); skip_summary = False; continue
        if l in headers or re.fullmatch(r"[\d\s.,;:]+", l):
            continue
        if re.match(r"^(KAP|CAP)\.\s+[IVXLC]+\.?", l):
            skip_summary = True; continue
        if skip_summary and re.match(r"^\d+(,\s*\d+)*\s", l):
            continue                                  # chapter summary lines start with verse refs
        skip_summary = False
        l = re.sub(r"\[\s*(\.\.\.|…)\s*\]", " ", l)
        l = re.sub(r"^\d+\s+", "", l)                # verse numbers
        l = re.sub(r"(?<!\w)\d+(?!\w)", " ", l)
        l = re.sub(r"\s+", " ", l).strip()
        if re.fullmatch(r"[A-Z]", l) or not re.search(r"[^\W\d_]{2,}", l):
            continue
        if is_latin(l, 0.5, 3):
            nl += 1; continue
        out.append(l)
    lines = join_hyphens(out, marks=("-",))
    text = re.sub(r"\n{2,}", "\n", "\n".join(lines)).strip()
    return text, notes + (f" {nl} Latin lines dropped." if nl else "")


if __name__ == "__main__":
    for key in sys.argv[1:] or SRC:
        text, notes = build(key)
        s = SRC[key]
        emit("eus", s[2], "Basque", s[3], s[4], s[5], BASE.format(s[0]), LIC, False, notes, text)
