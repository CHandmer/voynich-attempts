"""Peder Månssons skrifter på svenska (ed. R. Geete 1913-15), Project Runeberg OCR text -> c1400 file.
Text section only (from SJÖKONSULATET to before 'Ändringar och rättelser'); running headers, line numbers, folio refs, editor's MS refs (Cod.),
upper-case headings, OCR junk characters dropped; hyphenated line breaks joined; Latin lines dropped."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, join_hyphens

URL = "https://runeberg.org/download.pl?mode=ocrtext&work=geetepm"

if __name__ == "__main__":
    p = fetch(URL, rawdir("runeberg") / "geetepm.zip")
    L = p.read_text(encoding="utf-8", errors="replace").splitlines()
    a = next(i for i, l in enumerate(L) if l.strip().replace(" ", "") == "SJÖKONSULATET")
    b = next(i for i, l in enumerate(L) if l.startswith("Ändringar (i texten) och rättelser"))
    out, drop = [], 0
    for l in L[a + 1:b]:
        s = l.strip()
        if not s:
            continue
        if (re.match(r"^\d+\s+[A-ZÅÄÖ][\wåäöÅÄÖ ()»«-]+\.?$", s) or re.match(r"^[A-ZÅÄÖ][\wåäöÅÄÖ ()»«-]+\.\s+\d+$", s)
                or "Peder Månssons Skrifter" in s or "Cod." in s or re.fullmatch(r"\d+\s*[rv]\.?", s)):
            drop += 1; continue
        letters = [c for c in s if c.isalpha()]
        if not letters or sum(c.isupper() for c in letters) > 0.7 * len(letters):
            drop += 1; continue
        s = re.sub(r"\s+\d+\s*[rv]\.\s*$", "", s)                 # folio ref
        s = re.sub(r"^(\d+|[0-9][o0-9])\s+", "", s)               # leading line numbers (incl. OCR '3o')
        s = re.sub(r"\s+\d+$", "", s)                             # trailing line/chapter numbers
        s = re.sub(r"[#|■□®©»«¡{}\[\]°^*<>/]", "", s)
        s = re.sub(r"(?<=\w)[?’'](?=\w)", "", s)
        s = re.sub(r"(?<!\w)\d+(?!\w)", " ", s)
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            out.append(s)
    out = join_hyphens(out, marks=("-",))
    nl = sum(is_latin(o, 0.5, 3) for o in out)
    out = [o for o in out if not is_latin(o, 0.5, 3)]
    emit("swe", "peder_mansson", "Early Modern Swedish (late Old Swedish)", "Peder Månssons skrifter på svenska (Sjökonsulatet, Stridskonst, Bondakonst, Konstbok, Stenbok, Bergsmanskonst, Barnabok ...), ed. R. Geete 1913-15",
         "c.1508-1524", "other", URL, "Public-domain edition; Project Runeberg OCR (free use)", False,
         f"Project Runeberg OCR (unproofread) of the diplomatic edition; editor's introduction, MS description and corrections list dropped; {drop} header/heading/apparatus lines and {nl} Latin lines dropped. "
         "Residual OCR noise: italic expansion letters misread (e.g. 'z', 'n', '?'), occasional '’'; includes calendar and recipe sections. Mixed technical genres (medical recipes in Konstbok/Strödda läkedomsråd).",
         "\n".join(out))
