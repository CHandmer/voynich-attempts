"""TOROT / PROIEL treebanks (syntacticus, PROIEL XML) -> c1400 files. Surface text rebuilt from token form + presentation-before/after;
empty tokens skipped; one line per <div> (chapter/entry), long divs split every ~40 sentences. CC BY-NC-SA -> private."""
import sys, pathlib, re
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from c1400common import rawdir, fetch, emit
import lxml.etree as ET

RAWB = "https://raw.githubusercontent.com/syntacticus/syntacticus-treebank-data/main/{}.xml"
GROUPS = [
    ("orv", "torot_lives", "Old East Slavic / Church Slavonic (Muscovite)", ["torot/sergrad", "torot/stefan"],
     "TOROT: Epiphanius the Wise, Life of Sergij of Radonezh (Pachomian redaction) and Life of Stefan of Perm", "c.1396-1440s", "religious"),
    ("orv", "torot_tales", "Middle Russian", ["torot/afnik", "torot/const", "torot/drac", "torot/zadon"],
     "TOROT: Afanasij Nikitin's Journey beyond Three Seas, Tale of the Taking of Constantinople, Tale of Dracula, Zadonshchina", "c.1400-1490", "literary"),
    ("orv", "torot_novgorod1", "Old Novgorodian / Old East Slavic", ["torot/nov-sin"],
     "TOROT: First Novgorod Chronicle, Synodal MS", "13th-14th c. (MS)", "chronicle"),
    ("orv", "torot_domostroj", "Middle Russian", ["torot/domo"], "TOROT: Domostroj", "16th c.", "other"),
    ("chu", "torot_suprasliensis", "Old Church Slavonic", ["torot/supr"], "TOROT: Codex Suprasliensis", "10th-11th c.", "religious"),
    ("chu", "ocs_gospels", "Old Church Slavonic", ["proiel/marianus", "torot/zogr"], "PROIEL/TOROT: Codex Marianus + Codex Zographensis (gospels)", "10th-11th c.", "bible"),
]


def text_of(path):
    lines = []
    for _, div in ET.iterparse(str(path), tag="div"):
        sents = []
        for s in div.iter("sentence"):
            buf = []
            for t in s.iter("token"):
                f = t.get("form")
                if f is None:
                    continue
                buf.append((t.get("presentation-before") or "") + f + (t.get("presentation-after") or " "))
            st = re.sub(r"\s+", " ", "".join(buf)).strip()
            if st:
                sents.append(st)
        for i in range(0, len(sents), 40):
            lines.append(" ".join(sents[i:i + 40]))
        div.clear()
    return lines


if __name__ == "__main__":
    d = rawdir("syntacticus")
    for iso3, slug, lang, files, work, date, genre in GROUPS:
        lines, counts = [], []
        for f in files:
            p = fetch(RAWB.format(f), d / (f.replace("/", "_") + ".xml"))
            ls = text_of(p)
            ls = [re.sub(r"(?<!\w)\d+(?!\w)", " ", l).strip() for l in ls]
            counts.append(f"{f.split('/')[1]} {sum(len(l.split()) for l in ls)}")
            lines += [l for l in ls if l]
        notes = (f"Surface text rebuilt from treebank tokens (editorial punctuation from presentation attributes; editions' normalisation as in TOROT/PROIEL, "
                 f"abbreviations expanded per source edition). Components (words): {', '.join(counts)}.")
        if "afnik" in " ".join(files):
            notes += " Afanasij Nikitin contains Persian/Turkic/Arabic passages in Cyrillic (original)."
        emit(iso3, slug, lang, work, date, genre, "https://github.com/syntacticus/syntacticus-treebank-data", "CC BY-NC-SA 4.0 (TOROT/PROIEL)", True, notes, "\n".join(lines))
