"""Admonter Bartholomäus (Cod. 329, fol. 1r-36v + 178), diplomatic print by A. Tesch (Graz 2007) -> c1400 file.
Keeps indented MS lines; drops folio/line numbers, footnotes (column-0 lines), title block; joins '=' line breaks; unwraps (expansions)."""
import sys, pathlib, re, subprocess
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin

URL = "https://static.uni-graz.at/fileadmin/Literaturpfade/Admont/Bartholomaeus_Lesetext.pdf"

if __name__ == "__main__":
    pdf = fetch(URL, rawdir("admont") / "bartholomaeus.pdf")
    txt = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    lines, started = [], False
    for l in txt.replace("\f", "\n").splitlines():
        if not l.strip():
            continue
        if re.match(r"^\s*1ra\b", l):
            started = True
        if not started:
            continue
        ind = len(l) - len(l.lstrip())
        if ind < 5:
            continue                                         # footnotes
        s = re.sub(r"^\s*(\d+[rv][ab]?|\d+)\s{2,}", "", l).strip()
        s = re.sub(r"^\d+[rv][ab]?\s+", "", s)
        lines.append(s)
    out = []
    for s in lines:
        s = re.sub(r"(?<=\s)\d+(?=\s|$)|(?<=\S)\s\d+$", " ", s)
        s = re.sub(r"[()]", "", s).replace("*", "").replace(" / ", " ").replace("/", " ").replace(" . ", " ")
        s = re.sub(r"\s+", " ", s).strip()
        if out and out[-1].endswith("="):
            out[-1] = out[-1][:-1] + s
        else:
            out.append(s)
    out = [o.rstrip("=") for o in out if o]
    nl = sum(is_latin(o, 0.6, 3) for o in out)
    out = [o for o in out if not is_latin(o, 0.6, 3)]
    emit("gmh", "admont_bartholomaeus", "Early New High German (Bavarian-Austrian)", "Admonter Bartholomäus (Admont Cod. 329, fol. 1r-36v, 178), diplomatic print (A. Tesch 2007)",
         "15th c. (MS; date not verified)", "medical", URL, "Not stated (university web PDF)", True,
         f"Diplomatic transcription; folio/line numbers, footnotes, title block, virgules and footnote refs removed; '=' line-break hyphens joined; "
         f"(expansions) unwrapped; {nl} Latin lines dropped; short Latin phrases remain. MS lines kept as lines.", "\n".join(out))
