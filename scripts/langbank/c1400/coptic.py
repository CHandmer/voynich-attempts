"""Coptic SCRIPTORIUM Bohairic corpora (TT format) -> Bohairic Coptic c1400 files.
Words = norm_group bound groups; one line per verse (verse_n span). Files: bohairic.nt (bible) and Bohairic hagiography (Life of Shenoute, Life of Isaac, Lausiac History)."""
import sys, pathlib, re, zipfile, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit

URL = "https://github.com/CopticScriptorium/corpora/raw/master/bohairic.nt/bohairic.nt_TT.zip"
RAW = "https://raw.githubusercontent.com/CopticScriptorium/corpora/master/"
HAGIO = [("bohairic-life-shenoute/bohairic.life.shenoute_TT", ["bohairic.life.shenoute_01.tt", "bohairic.life.shenoute_02.tt", "bohairic.life.shenoute_03.tt"]),
         ("bohairic-life-isaac/bohairic.life.isaac_TT", ["bohairic.life.isaac01.tt", "bohairic.life.isaac02.tt", "bohairic.life.isaac03.tt"]),
         ("bohairic-lausiac/bohairic.lausiac_TT", ["bohairic.lausiac_01.tt", "bohairic.lausiac_02.tt", "bohairic.lausiac_03.tt"])]


def tt_lines(s, lic):
    m = re.search(r'license="([^"]*)"', s)
    lic.add(re.sub(r"<[^>]+>", "", html.unescape(m.group(1))) if m else "?")
    out = []
    for verse in re.split(r"<verse_n ", s)[1:]:
        groups = [html.unescape(g) for g in re.findall(r'<norm_group norm_group="([^"]*)"', verse)]
        line = " ".join(g for g in groups if re.search(r"\w", g))
        if line:
            out.append(line)
    return out


if __name__ == "__main__":
    d = rawdir("coptic")
    which = sys.argv[1:] or ["nt", "hagio"]
    if "nt" in which:
        z = zipfile.ZipFile(fetch(URL, d / "bohairic.nt_TT.zip"))
        out, lic = [], set()
        for n in sorted(x for x in z.namelist() if x.endswith(".tt")):
            out += tt_lines(z.read(n).decode("utf-8"), lic)
        emit("cop", "bohairic_nt", "Bohairic Coptic", "Bohairic New Testament (Coptic SCRIPTORIUM bohairic.nt, from Marcion/H. Takla text)",
             "c.7th-9th c. text; medieval MSS", "bible", "https://github.com/CopticScriptorium/corpora/tree/master/bohairic.nt",
             "CC BY-SA 4.0 (per-file licence: " + ", ".join(sorted(lic)) + ")", False,
             "Classical baseline (not in window). Bound groups rebuilt as words from norm_group (normalised spelling: no supralinear strokes or jinkim); one line per verse; English translation layer ignored. "
             "bohairic.ot not added (NT already gives a bible sample); non-biblical Bohairic in c1400_cop_bohairic_hagiography.",
             "\n".join(out))
    if "hagio" in which:
        out, lic = [], set()
        for folder, files in HAGIO:
            for f in files:
                p = fetch(RAW + folder + "/" + f, d / "hagio" / f, delay=1.0)
                out += tt_lines(p.read_text(encoding="utf-8"), lic)
        emit("cop", "bohairic_hagiography", "Bohairic Coptic", "Bohairic hagiography (Coptic SCRIPTORIUM): Life of Shenoute (attr. Besa), Life of Isaac of Alexandria, Lausiac History (Bohairic)",
             "c.7th-9th c. compositions; medieval MSS", "religious", "https://github.com/CopticScriptorium/corpora/tree/master/bohairic-life-shenoute",
             "per-file licences: " + ", ".join(sorted(lic)), False,
             "Classical baseline (not in window). Bound groups rebuilt as words from norm_group (normalised spelling: supralinear strokes and jinkim removed, as in the NT file); one line per verse/segment; English translation layer ignored.",
             "\n".join(out))
