"""T.C. Kültür ve Turizm Bakanlığı e-books (Old Anatolian Turkish mesnevîs in scholarly Latin transcription) -> c1400 files.
Landing URL fetched fresh each run (redirects to a 300-s signed link). Keeps couplets only: drops line numbers, page numbers,
upper-case section headings, Arabic Qur'an/hadith quotations (lines with sura/ayah refs or without a hemistich partner), editor's intro."""
import sys, pathlib, re, subprocess
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit

SRC = {
    "garib": ("https://ekitap.ktb.gov.tr/Eklenti/10669,garib-namepdf.pdf?0", "garibname.pdf", (18, 534), "slash",
              "asik_pasa_garibname", "Âşık Paşa, Garib-nâme (1330), ed. Kemal Yavuz, KTB e-book", "1330", "religious"),
    "iskender": ("https://ekitap.ktb.gov.tr/Eklenti/10667,ahmediskendernameyasarakdoganpdf.pdf?0", "iskendername.pdf", (3, 505), "numbered",
                 "ahmedi_iskendername", "Ahmedî, İskender-nâme (c.1390-1410), ed. Yaşar Akdoğan, KTB e-book", "c.1390-1410", "verse"),
}
CAPS = re.compile(r"^[A-ZÂÎÛÇŞĞİÖÜÌ’'\-\s.,:hA-Z]+$")


def page_lines(pdf, a, b):
    txt = subprocess.run(["pdftotext", "-layout", "-f", str(a), "-l", str(b), str(pdf), "-"], capture_output=True, text=True).stdout
    return txt.replace("\f", "\n").splitlines()


def caps(l):
    letters = [c for c in l if c.isalpha()]
    return letters and sum(c.isupper() for c in letters) > 0.7 * len(letters)


def norm(l):
    l = l.replace("_", " ")
    return re.sub(r"\s+", " ", l).strip()


def extract_slash(lines):
    out, drop = [], 0
    for l in lines:
        s = l.strip()
        if " / " not in s:
            if s and not re.fullmatch(r"\d+", s):
                drop += 1
            continue
        s = re.sub(r"^\d+\s+", "", s)
        if re.search(r"\d+/\d+", s) or caps(s):
            drop += 1; continue
        a, _, b = s.partition(" / ")
        out += [norm(a), norm(b)]
    return out, drop


def extract_numbered(lines):
    out, drop, i = [], 0, 0
    while i < len(lines):
        s = lines[i].strip()
        m = re.match(r"^(\d+)\.\s*(\S.*)$", s)
        if m and not caps(m.group(2)):
            out.append(norm(m.group(2)))
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines):
                t = lines[j].strip()
                if t and not re.match(r"^\d+\.", t) and not caps(t) and not re.fullmatch(r"\d+", t) and lines[j].startswith(" "):
                    out.append(norm(t)); i = j
        elif s and not re.fullmatch(r"\d+", s):
            drop += 1
        i += 1
    return out, drop


if __name__ == "__main__":
    d = rawdir("ktb")
    for key in sys.argv[1:] or SRC:
        url, fn, (a, b), mode, slug, work, date, genre = SRC[key]
        pdf = fetch(url, d / fn)
        lines = page_lines(pdf, a, b)
        out, drop = (extract_slash if mode == "slash" else extract_numbered)(lines)
        notes = (f"Scholarly Latin transliteration (with â î û, ‘ ’ for ayn/hamza) of the Arabic-script original; couplets split into hemistich lines. "
                 f"Editor's introduction, headings, line/page numbers dropped; {drop} non-couplet lines dropped (headings, Arabic quotations, notes). "
                 "Transliteration conventions affect character statistics; some Arabic/Persian loan phrases remain inside verses.")
        emit("ota", slug, "Old Anatolian Turkish", work, date, genre, url,
             "(c) T.C. Kültür ve Turizm Bakanlığı (free e-book download; no reuse licence)", True, notes, "\n".join(out))
