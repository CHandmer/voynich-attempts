"""M. Nemeth, The Western Karaim Torah (Brill 2021, OA; PDF via the Internet Archive mirror of OAPEN 20.500.12657-48331)
-> kdr_nemeth-torah.txt. Karaim transcription pages alternate with English translation pages. Kept: pages whose lines are
mostly '(n)'-numbered MS lines and that are not English (stopword test); only body-size words (drops footnote apparatus,
Hebrew catchwords, folio marks, running-head book names). Removed: MS line numbers (n), verse numbers [n], footnote
markers, editorial brackets (|..| editor insertions and <..> deletions removed with content; {..} other-hand insertions
kept without braces; ⸤..⸣ markers removed). Hyphenation re-joined; split combining accents re-attached."""
import sys, pathlib, re, subprocess, collections, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import rawdir, fetch, emit, cap_units
from lxml import etree

D = rawdir("karaim_torah")
URL = "https://archive.org/download/oapen-20.500.12657-48331/9789004447370.pdf"
pdf = fetch(URL, D / "9789004447370.pdf")
out = D / "torah.bbox.html"
if not out.exists():
    subprocess.run(["pdftotext", "-bbox-layout", str(pdf), str(out)], check=True)
root = etree.parse(str(out), etree.HTMLParser(encoding="utf-8")).getroot()
EN = set("the and of to he his they them that is was said with for in you your their it be from".split())
BODY = 11.0
STAND = set("da ki ol ošol osol anyn bar alar edi men sen ne -".split())
HEB = re.compile(r"[֐-׿יִ-ﭏ]")
pages = []
for i, pg in enumerate(root.xpath("//*[local-name()='page']"), 1):
    lines = []
    for ln in pg.xpath(".//*[local-name()='line']"):
        ws = [w for w in ln.xpath(".//*[local-name()='word']")
              if abs(float(w.get("ymax")) - float(w.get("ymin")) - BODY) <= 0.6]
        t = " ".join(html.unescape("".join(w.itertext())) for w in ws).strip()
        if t: lines.append(t)
    pages.append((i, lines))

books = ["Genesis", "Exodus", "Leviticus", "Numbers", "Deuteronomy"]
kept_pages, units, cur_book = [], collections.OrderedDict(), None
for i, lines in pages:
    numbered = sum(bool(re.match(r"^\(\d+\)", l)) for l in lines)
    words = re.findall(r"[a-z]+", " ".join(lines).lower())
    en = sum(w in EN for w in words) / max(1, len(words))
    if numbered < 5 or en > 0.08:
        continue
    kept_pages.append(i)
    body = []
    for l in lines:
        m = re.match(r"^\d+\s+(Genesis|Exodus|Leviticus|Numbers|Deuteronomy)\s+\d+$|^(Genesis|Exodus|Leviticus|Numbers|Deuteronomy)\s+\d+\s+\d+$", l)
        if m:
            cur_book = m.group(1) or m.group(2); continue
        if re.fullmatch(r"\d+", l): continue
        l = re.sub(r"^\(\d+\)\s*", "", l)
        body.append(l)
    units.setdefault(cur_book or "Genesis", []).append(body)


def clean(lines):
    s = ""
    for l in lines:
        if re.search(r"\w-$", s) and l[:1].isalpha():
            s = s[:-1] + l
        else:
            s = (s + " " + l) if s else l
    s = HEB.sub(" ", s)
    s = re.sub(r"‏|‎|‪|‫|‬", "", s)
    s = re.sub(r"\[\d+\]", "\n", s)                           # verse numbers -> line breaks (before bracket removal)
    s = re.sub(r"\|[^|]*\|", " ", s)                          # editor insertions
    s = re.sub(r"⟨[^⟩]*⟩", " ", s)                            # deletions
    s = re.sub(r"⸣\s*\d+", "", s)                              # footnote markers
    s = re.sub(r"[⸤⸣{}]", "", s)
    s = re.sub(r"(?<=[^\W\d])\d+\b|(?<=[\]\)])\d+\b", "", s)   # footnote markers glued to words / brackets
    s = re.sub(r"\[\s*…\s*\]|\(\s*\d+\s*\)|\[(Genesis|Exodus|Leviticus|Numbers|Deuteronomy)\s+\d+\]", " ", s)
    s = re.sub(r"[\[\]]", "", s)                             # restored letters: keep, drop brackets
    s = re.sub(r"(\w[́̀̂])\s(?=[a-zà-ž]{1,2}\b)", r"\1", s)  # 'jerd́ a' -> 'jerd́a'
    A = chr(0x301)
    s = re.sub(r"(\w) (\w) ?" + A + r" ([\w-]+)",
               lambda m: m.group(1) + m.group(2) + A + ("" if m.group(3) not in STAND else " ") + m.group(3), s)
    s = re.sub(" " + A + "(?= )", A, s)                          # remaining floating accents attach left
    s = re.sub(r"\b(Genesis|Exodus|Leviticus|Numbers|Deuteronomy)\s+\d+\b", " ", s)
    s = re.sub(r"[" + chr(0x2e22) + chr(0x2e25) + r"]|(?<!\w)\d+(?!\w)", " ", s)
    s = re.sub(r"\s+([.,;:!?])", r"\1", s)
    s = re.sub(r"(?<=\s)\.(?=\s)", " ", s)                   # catchword dots left after Hebrew removal
    return "\n".join(re.sub(r"[ \t]+", " ", x).strip(" .") for x in s.split("\n") if re.search(r"\w", x))


ulist = [(b, "\n".join(clean(body) for body in v)) for b, v in units.items()]
text, used = cap_units(ulist)
print("pages", len(kept_pages), kept_pages[:3], kept_pages[-3:], [(b, len(t.split())) for b, t in ulist])
emit("kdr", "nemeth-torah", "Karaim (Western)", "M. Nemeth, The Western Karaim Torah: critical edition of a manuscript from 1720 (Brill 2021)",
     "historical", "bible", "https://archive.org/details/oapen-20.500.12657-48331",
     "CC BY-NC-ND 4.0 (stated in the PDF; Brill open access)", True,
     f"Karaim transcription pages only ({len(kept_pages)} pages; facing English translation pages, introduction, glossary, "
     f"facsimiles dropped). Removed footnote apparatus (smaller font), Hebrew catchwords, MS line numbers, folio marks, "
     f"verse numbers (used as line breaks), editor insertions |..| and deletions, footnote markers; square brackets of "
     f"restored letters removed (letters kept). Covers Genesis-Deuteronomy (whole Pentateuch).",
     text)
