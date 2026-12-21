"""D. Basaldella, Atti notarili maltesi del XV e XVI secolo (Ca' Foscari thesis) -> Sicilian (Malta) vernacular file.
Edition section only (printed pp.165-234 = PDF pp.166-235). Keeps indented text lines; drops document headings/descriptions,
footnotes, page numbers, line numbers, line/folio markers, lacunae; unwraps (expansions) and [supplements]; drops Latin lines and sentences."""
import sys, pathlib, re, subprocess
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, strip_latin_sentences

URL = "https://iris.unive.it/retrieve/de5a420a-df79-4e2e-94fe-511530f4dff5/837261-1229828.pdf"


def clean(s):
    s = re.sub(r"\[\d+[rv]\]", " ", s)
    s = re.sub(r"\[\s*\.\s*\.\s*\.\s*\]|\*\s*\*\s*\*|\(\?\)|\(…\)|\(\.\.\.\)", " ", s)
    s = s.replace("||", " ").replace("|", " ")
    s = re.sub(r"[()\[\]]", "", s)
    s = re.sub(r"(?<=[^\W\d_])\d+", "", s)
    s = re.sub(r"(?<!\w)\d+(?!\w)", " ", s)
    return re.sub(r"\s+", " ", s).strip()


if __name__ == "__main__":
    d = rawdir("iris")
    pdf = fetch(URL, d / "basaldella.pdf")
    out, ndesc, skip = [], 0, True
    for p in range(166, 236):
        t = subprocess.run(["pdftotext", "-layout", "-f", str(p), "-l", str(p), str(pdf), "-"], capture_output=True, text=True).stdout
        for l in t.replace("\f", "").splitlines():
            if not l.strip():
                continue
            if re.match(r"^\s{0,4}\d{2,4}(\s*$|\s+\S+\]|\s+MS:)", l) or re.match(r"^\s{0,4}\d{3,4} \S", l) and "]" in l:
                break                                          # footnote block
            st = l.strip()
            caps_ = [c for c in st if c.isalpha()]
            if "(NAV," in st or (caps_ and sum(c.isupper() for c in caps_) > 0.7 * len(caps_) and len(caps_) > 6):
                skip = True; continue                          # new document heading -> skip description
            m = re.match(r"^\s*(\d+)\s{2,}(\S.*)$", l) or re.match(r"^(\d{1,4})\s+(\S.*)$", l)
            if skip:
                if st.startswith("inizio r.") or m or re.match(r"^\[\d+[rv]\]", st):
                    skip = False
                else:
                    ndesc += 1; continue
            if m:
                s = m.group(2)
            else:
                indent = len(l) - len(l.lstrip())
                s = l.strip()
                if indent > 12 or re.fullmatch(r"\d+", s):
                    ndesc += 1; continue
            if s.startswith("inizio r.") or s in ("(…)", "(...)") or re.search(r"\(NAV,|\bcc?\. \d+[rv]", s):
                continue
            letters = [c for c in s if c.isalpha()]
            if letters and sum(c.isupper() for c in letters) > 0.7 * len(letters):
                continue
            s = clean(s)
            if s:
                out.append(s)
    # join wrapped lines into paragraph-ish units for Latin sentence filtering
    kept, nl = [], 0
    for s in out:
        if is_latin(s, 0.5, 3):
            nl += 1; continue
        s2, nd = strip_latin_sentences(s, 0.5, 4) if len(s.split()) > 8 else (s, 0)
        nl += nd
        if s2:
            kept.append(s2)
    notes = (f"Edition section only; Sicilian (as written in Malta) notarial vernacular: dowry memorials, inventories, depositions. Abbreviation expansions and "
             f"[supplements] unwrapped; | and || line markers, folio markers, lacunae, line numbers, footnotes dropped; {ndesc} editor description lines dropped; "
             f"{nl} Latin lines/sentences dropped, but Latin formulae and abbreviations (it., in primis, v(idelicet)) remain inside vernacular lines; Maltese/Arabic loanwords and names present.")
    emit("scn", "malta_notarial", "Sicilian (Malta)", "D. Basaldella, Atti notarili maltesi del XV e XVI secolo: edizione (Ca' Foscari thesis)",
         "15th-16th c.", "merchant", URL, "Open-access thesis; no licence stated", True, notes, "\n".join(kept))
