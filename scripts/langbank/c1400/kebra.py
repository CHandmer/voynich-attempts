"""Kǝbra nagaśt, Beta maṣāḥǝft TEI (first edition div, xml:id rhced) -> Ge'ez c1400 file.
<ab> text only (chapter labels dropped); word divider ፡ -> space; Ethiopic numerals dropped; one line per chapter."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit
import lxml.etree as ET

URL = "https://raw.githubusercontent.com/BetaMasaheft/Works/master/1001-2000/LIT1709Kebran.xml"
T = "{http://www.tei-c.org/ns/1.0}"
XID = "{http://www.w3.org/XML/1998/namespace}id"

if __name__ == "__main__":
    root = ET.parse(str(fetch(URL, rawdir("betamasaheft") / "LIT1709Kebran.xml"))).getroot()
    ed = next(d for d in root.iter(T + "div") if d.get("type") == "edition" and d.get(XID) == "rhced")
    out = []
    for ab in ed.iter(T + "ab"):
        t = "".join(ab.itertext())
        t = t.replace("፡", " ")
        t = re.sub(r"[፩-፼]+", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        if t:
            out.append(t)
    emit("gez", "kebra_nagast", "Ge'ez (Classical Ethiopic)", "Kǝbra nagaśt (Glory of the Kings), Beta maṣāḥǝft TEI edition (Bezold 1905 text)",
         "early 14th c. (composition)", "religious", URL, "CC BY-SA 4.0 (Beta maṣāḥǝft)", False,
         "Fidal script; word divider ፡ replaced by space (other Ethiopic punctuation ። ፤ ፨, which stands as separate tokens, removed by the shared punctuation-token filter); Ethiopic numerals and chapter labels dropped; "
         "second (partial) edition div 'traces' not used. One line per chapter.", "\n".join(out))
