"""Abdülvehhâb bin Yûsuf, Müntahab-ı Fi't-Tıbb (Pamukkale MA thesis, transcribed text pp.158-306) -> c1400 file.
Keeps only numbered manuscript lines (folio + line no.), drops footnotes (modern Turkish translations), page numbers, footnote refs and
tokens from the garbled Arabic-font layer (any token with characters outside the transliteration alphabet)."""
import sys, pathlib, re, subprocess
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, join_hyphens

URL = "https://gcris.pau.edu.tr/bitstreams/bc2f11b2-9057-4c9e-95c3-e5c045b4a850/download"
OK = re.compile(r"^[a-zA-ZçğıöşüÇĞİÖŞÜâîûêôÂÎÛāįūēōĥħķśŧźżžǾǿėñŝġĠĀĪŪĤĦĶŚŦŹŻŽŜÑḳḥṣṭẓ̇’'\-]+[.,;:!?]*$")
LINE = re.compile(r"^\s*(?:\d+[AB]\s+)?(\d{1,2})\s+(\S.*)$")

if __name__ == "__main__":
    d = rawdir("pau")
    pdf = fetch(URL, d / "muntahab.pdf")
    txt = subprocess.run(["pdftotext", "-layout", "-f", "158", "-l", "306", str(pdf), "-"], capture_output=True, text=True).stdout
    out, bad = [], 0
    for l in txt.replace("\f", "\n").splitlines():
        m = LINE.match(l)
        if not m or int(m.group(1)) > 15:
            continue
        toks = []
        for t in m.group(2).split():
            if OK.match(t):
                toks.append(t)
            elif not t.isdigit():
                bad += 1
        if toks:
            out.append(" ".join(toks))
    out = join_hyphens(out, marks=("-",))
    notes = (f"Scholarly transliteration of an Old Anatolian Turkish medical compendium (1413-21). Only numbered MS lines kept; footnotes/modern translations, "
             f"page/footnote numbers and {bad} garbled Arabic-font tokens (Arabic quotations rendered in a broken legacy font) removed. "
             "Arabic quotations therefore leave gaps inside lines; occasional Arabic loan phrases in transliteration remain.")
    emit("ota", "muntahab_tibb", "Old Anatolian/Ottoman Turkish", "Abdülvehhâb bin Yûsuf, Müntahab-ı Fi't-Tıbb (M. Güven PhD thesis, Pamukkale 2005)",
         "1413-1421", "medical", URL, "University repository thesis; no reuse licence stated", True, notes, "\n".join(out))
