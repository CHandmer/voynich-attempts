"""SENIE (Corpus of Early Written Latvian, CLARIN-LV, Unicode unhyphened TEI) -> 16th-century Latvian file.
Only <div type=Language lang=Latvian> segments outside Comment/Remark/Title divs; <sic> kept, <corr> dropped; texts dated 15xx."""
import sys, pathlib, re, zipfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, join_hyphens
import lxml.etree as ET

URL = "https://repository.clarin.lv/repository/xmlui/bitstream/handle/20.500.12574/141/SENIE_Unicode_unhyphened.tei.xml.zip?sequence=3&isAllowed=y"
NS = "{http://www.tei-c.org/ns/1.0}"
SKIP = {"Comment", "Remark", "Title (column)", "Title (even)", "Title (odd)"}


def seg_text(el):
    parts = [el.text or ""]
    for c in el:
        tag = c.tag.replace(NS, "")
        if tag != "corr":
            parts.append("".join(c.itertext()))
        parts.append(c.tail or "")
    return "".join(parts)


if __name__ == "__main__":
    zp = fetch(URL, rawdir("senie") / "SENIE_Unicode_unhyphened.tei.xml.zip")
    z = zipfile.ZipFile(zp)
    root = ET.fromstring(z.read(z.namelist()[0]))
    out, used = [], []
    for tei in root.iter(NS + "TEI"):
        fd = tei.find(f".//{NS}fileDesc")
        date = (tei.findtext(f".//{NS}date") or "").strip()
        if not re.match(r"^15\d\d", date):
            continue
        title = tei.findtext(f".//{NS}title") or ""
        n0 = len(out)
        for para in tei.iter(NS + "div"):
            if para.get("type") != "Paragraph":
                continue
            segs = []
            for d in para.iter(NS + "div"):
                if d.get("type") == "Language" and d.get("lang") == "Latvian":
                    anc, bad = d.getparent(), False
                    while anc is not None:
                        if anc.get("type") in SKIP:
                            bad = True; break
                        anc = anc.getparent()
                    if not bad:
                        segs.append(re.sub(r"\s+", " ", seg_text(d)).strip())
            segs = [s for s in segs if s]
            if segs:
                joined = join_hyphens(segs, marks=("-", "=", "⸗"))
                t = " ".join(joined)
                t = re.sub(r"(?<!\w)\d+(?!\w)", " ", t)
                t = re.sub(r"\s+", " ", t).strip()
                if re.search(r"[^\W\d_]{2,}", t):
                    out.append(t)
        used.append(f"{fd.get('id')} ({date}, {title}): {sum(len(x.split()) for x in out[n0:])} words")
    emit("lav", "senie_16c", "Old Latvian", "SENIE corpus: all 16th-century Latvian texts (Catechismus Catholicorum 1585, Enchiridion 1586, Evangelia und Episteln 1587, Undeudsche Psalmen 1587, Paternoster versions 1507-1593)",
         "1507-1593", "religious", "http://hdl.handle.net/20.500.12574/141", "CC BY-SA 4.0 (CLARIN-LV)", False,
         "Only segments tagged lang=Latvian (German/Latin title pages, prefaces and parallel text removed); comments, remarks and running titles dropped; "
         "original spelling (Unicode, long s) with <sic> readings, <corr> dropped; line-end hyphens joined; numbers dropped. Paragraph = line. Texts: " + "; ".join(used),
         "\n".join(out))
