"""Ómagyar Korpusz (HUN-REN NYTK) diplomatic (3a) codex transcriptions -> c1400_ohu_{codex}.txt.
Conventions differ per codex (checked against the normalised layer and context):
 Bécsi/Müncheni: [..] = scribal deletions (dropped); Jókai: [..]/{..} = abbreviation expansions (kept), (..) = deletions (dropped);
 Apor/Érdy: [..] = editorial restorations (kept), <..> = unclear/inserted (kept, wrapper removed), '.' placeholders dropped.
All: page/folio markers {12}, {8ra}, {} dropped; '-@@' line-break hyphens joined; '== ==' (no space in MS) joined to keep MS word division;
Γ, ¶ paragraph signs dropped; Érdy MS lines merged into paragraphs with hyphen joins; Latin lines/sentences dropped (share of Latin-Bible vocabulary >= 0.45)."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit, is_latin, strip_latin_sentences, join_hyphens, paragraphs, join_linebreak_splits

LIC = "not stated; public research corpus of HUN-REN Nyelvtudományi Kutatóközpont (MGTSZ / Ómagyar Korpusz)"
CODS = [  # id, slug, work, date, genre, bracket_mode
    ("BecsiK", "becsi", "Bécsi kódex (Hussite Bible: OT prophets, Ruth, Judith, Esther, Daniel, Maccabees)", "c.1416-1450 transl.; copy mid-15th c.", "bible", "del"),
    ("MunchK", "muncheni", "Müncheni kódex (four Gospels, Hussite translation)", "1466", "bible", "del"),
    ("JokK", "jokai", "Jókai-kódex (Franciscan legend, Life of St Francis)", "c.1440", "religious", "keep"),
    ("AporK", "apor", "Apor-kódex (psalter, canticles, prayers)", "late 15th - early 16th c.", "religious", "keep"),
    ("ErdyK", "erdy", "Érdy-kódex (Carthusian sermons and legends)", "c.1524-1527", "religious", "keep"),
]


def clean(s, mode, cid):
    s = re.sub(r"\{(?:ó?\d+[a-z]*|)\}", " ", s)           # page/folio markers
    s = s.replace("-@@", "").replace("@@", "")
    s = s.replace("== ==", "").replace("==", "")
    if mode == "del":
        s = re.sub(r"\[[^\]\n]*\]", "", s)
        s = re.sub(r"\(([^)\n]*)\)", r"\1", s)
    else:
        s = re.sub(r"\(([^)\n]*)\)", "", s) if cid == "JokK" else re.sub(r"\(([^)\n]*)\)", r"\1", s)
        s = re.sub(r"\[([^\]\n]*)\]", lambda m: m.group(1).replace(".", ""), s)
        s = re.sub(r"<([^>]*)>", lambda m: m.group(1).replace(".", "").replace("/", ""), s)
    s = re.sub(r"\{([^}\n]*)\}", r"\1", s)                 # remaining expansions
    s = s.replace("[", "").replace("]", "")
    s = re.sub(r"[Γ¶]", " ", s)
    s = re.sub(r"\b\d+\b", " ", s)
    lines = s.split("\n")
    nj = 0
    if cid == "ErdyK":
        lines = join_hyphens(lines, marks=("-",))
        lines, nj = join_linebreak_splits(lines)
        lines = paragraphs(lines)
    out, nlat = [], 0
    for ln in lines:
        ln = re.sub(r"\s+", " ", ln).strip()
        if not ln:
            continue
        if is_latin(ln, 0.45, 3):
            nlat += 1; continue
        if cid == "ErdyK":
            ln, nd = strip_latin_sentences(ln)
            nlat += nd
            if not ln.strip():
                continue
        out.append(ln)
    return "\n".join(out), nlat, nj


d = rawdir("omagyar")
for cid, slug, work, date, genre, mode in CODS:
    url = f"https://omagyarkorpusz.nytud.hu/documents/kodexek/{cid}/3a/{cid}_3a.txt"
    p = fetch(url, d / f"{cid}_3a.txt")
    txt, nlat, nj = clean(p.read_text(encoding="utf-8"), mode, cid)
    notes = ("Diplomatic (betűhű, 3a) transcription, original spelling incl. ſ, ʒ, ꝛ, ⁊ and combining marks kept (NFC). "
             "Dropped page/folio markers, paragraph signs, numerals; '== ==' joins applied (MS word division); "
             + ("[..] scribal deletions removed. " if mode == "del" else "[..] expansions/restorations kept without brackets. ")
             + f"{nlat} Latin lines/sentences dropped (Latin-vocabulary heuristic); short Latin incipits inside Hungarian lines remain.")
    if cid == "ErdyK":
        notes += (f" MS lines merged into paragraphs, line-end hyphens joined; {nj} unhyphenated line-break word splits rejoined where "
                  "the joined form occurs elsewhere in the text; some splits remain. No normalised layer exists for this codex.")
    emit("ohu", slug, "Old Hungarian", work, date, genre, url, LIC, True, notes, txt)
